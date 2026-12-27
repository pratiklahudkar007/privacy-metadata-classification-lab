"""Synthetic-only metadata classification. Nothing here authorizes disclosure."""
from dataclasses import dataclass
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
import pandas as pd

FIELDS=['unique_fraction','contact_pattern_fraction','identifier_pattern_fraction','missing_fraction','avg_length']
DOMAINS={
 'finance':(['payee_contact','account_identifier','tax_reference','beneficiary'],['ledger_bucket','posting_period','product_code','branch_code']),
 'crm':(['client_email','contact_number','customer_ref','billing_contact'],['campaign_code','segment_name','sales_stage','channel']),
 'support':(['caller_id','reply_address','subscriber_contact','user_reference'],['resolution_code','queue','incident_type','ticket_state']),
 'hr':(['worker_reference','employee_contact','home_address','personal_email'],['job_family','cost_center','job_grade','office_region']),
 'training':(['learner_handle','student_contact','registration_identifier','guardian'],['course_code','lesson_title','subject_group','completion_stage']),
 'clinic_admin':(['patient_reference','appointment_contact','member_number','reply_to'],['room_code','service_category','visit_state','facility_code']),
 'logistics':(['recipient_alias','delivery_contact','consignee_id','destination_detail'],['route_code','fleet_status','shipment_stage','warehouse_zone']),
 'claims':(['claimant_key','insured_handle','reply_destination','beneficiary_contact'],['policy_type','claim_category','event_stage','coverage_code']),
}
SPLITS={'train':(['finance','crm','support','hr'],400,91),'validation':(['training','clinic_admin'],300,92),'test':(['logistics','claims'],350,93)}
def fixture():
    rows=[]
    for split,(domains,n,seed) in SPLITS.items():
        rng=np.random.default_rng(seed)
        for domain in domains:
            pos,neg=DOMAINS[domain]
            for i in range(n):
                sensitive=int(rng.random()<.37)
                # Simulated ambiguous labels and overlapping profile signals.
                name=rng.choice(pos if sensitive else neg)
                if rng.random()<.35:name=rng.choice(['reference','key','description','details','code','contact_flag'])
                if rng.random()<.12:name=rng.choice(neg if sensitive else pos)
                if rng.random()<.25:name=f'{domain}_{name}'
                shift=(split=='test')
                u=rng.beta(5,2) if sensitive else rng.beta(2.5,3.5)
                contact=rng.beta(2.0,5.0) if sensitive and rng.random()<.58 else rng.beta(.5,10)
                ident=rng.beta(2.4,4) if sensitive and rng.random()<.70 else rng.beta(.7,7)
                if shift: # distribution differs in held-out operational domains.
                    contact*=.68;ident*=.82
                if not sensitive and rng.random()<.19:ident=rng.beta(3,4)
                miss=rng.beta(.9,8)
                length=max(1,rng.normal(19 if sensitive else 12,8))
                rows.append(dict(id=f'{domain}-{i:04}',domain=domain,split=split,header=str(name),label=sensitive,
                          unique_fraction=float(u),contact_pattern_fraction=float(contact),identifier_pattern_fraction=float(ident),missing_fraction=float(miss),avg_length=float(length)))
    return pd.DataFrame(rows)
def fit(train,all_features=True):
    transformers=[('header',TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,max_features=700), 'header')]
    if all_features:transformers.append(('profile',StandardScaler(),FIELDS))
    pipe=Pipeline([('features',ColumnTransformer(transformers)),('model',LogisticRegression(C=1,max_iter=1000,random_state=42))])
    return pipe.fit(train,train.label)
def evaluate(y,p,lo,hi):
    if not 0<=lo<hi<=1:raise ValueError('Require 0 <= lo < hi <= 1')
    y=np.asarray(y);p=np.asarray(p);clear=p<=lo;restrict=p>=hi;review=~(clear|restrict)
    pos=y==1;neg=~pos
    n=len(y)
    return dict(n=n,positives=int(pos.sum()),negative=int(neg.sum()),clear=int(clear.sum()),restrict=int(restrict.sum()),review=int(review.sum()),
        false_clear=int((clear&pos).sum()),false_restrict=int((restrict&neg).sum()),
        false_clear_rate=round(float((clear&pos).sum()/max(1,pos.sum())),5),
        false_restrict_rate=round(float((restrict&neg).sum()/max(1,neg.sum())),5),
        coverage=round(float((clear|restrict).sum()/n),5))
def pick(y,p,max_false_clear=.05,max_false_restrict=.08):
    result=[]
    for lo in np.arange(0,.51,.025):
        for hi in np.arange(.525,1.001,.025):
            m=evaluate(y,p,float(lo),min(1.,float(hi)))
            if m['false_clear_rate']<=max_false_clear and m['false_restrict_rate']<=max_false_restrict:
                result.append((m['coverage'],-m['false_clear_rate'],-m['false_restrict_rate'],float(lo),min(float(hi),1.),m))
    _,_,_,lo,hi,m=max(result,key=lambda x:x[:5])
    return round(lo,3),round(hi,3),m
class Lab:
    def __init__(self):
        data=fixture();self.train=data[data.split=='train'].copy();self.val=data[data.split=='validation'].copy();self.test=data[data.split=='test'].copy()
        self.pipe=fit(self.train);self.text=fit(self.train,False)
        self.val['prob']=self.pipe.predict_proba(self.val)[:,1];self.test['prob']=self.pipe.predict_proba(self.test)[:,1]
        self.lo,self.hi,_=pick(self.val.label,self.val.prob)
        # Quantify unchanged policy on the held-out domains.
        self.val_metrics=evaluate(self.val.label,self.val.prob,self.lo,self.hi)
    def benchmark(self):
        d=self.test; y=d.label.to_numpy();p=d.prob.to_numpy();t=self.text.predict_proba(d)[:,1]
        def stats(x): return dict(ap=round(float(average_precision_score(y,x)),4),auc=round(float(roc_auc_score(y,x)),4),brier=round(float(brier_score_loss(y,x)),4))
        baseline=dict(n=len(y),false_clear=int(((p<.5)&(y==1)).sum()),false_restrict=int(((p>=.5)&(y==0)).sum()),review=0)
        return dict(train=len(self.train),validation=len(self.val),test=len(d),domains={k:v[0] for k,v in SPLITS.items()},
                    lo=self.lo,hi=self.hi,validation_policy=self.val_metrics,test_policy=evaluate(y,p,self.lo,self.hi),
                    domains_test={key:evaluate(group.label,group.prob,self.lo,self.hi) for key,group in d.groupby('domain')},
                    profile_plus_header=stats(p),header_only=stats(t),forced_half=baseline)
    def queue(self,domain='',route='',limit=50,offset=0):
        d=self.test
        rows=[]
        for r in d.itertuples():
            action='Low score' if r.prob<=self.lo else 'High score' if r.prob>=self.hi else 'Review'
            if domain and domain!=r.domain or route and route!=action:continue
            rows.append(dict(id=r.id,domain=r.domain,header=r.header,score=round(float(r.prob),5),route=action))
        rows.sort(key=lambda x:(x['route']!='Review',abs(x['score']-.5),x['id']))
        return {'total':len(rows),'rows':rows[offset:offset+limit]}
    def detail(self,id):
        d=self.test[self.test.id==id]
        if d.empty:raise KeyError(id)
        r=d.iloc[0]
        # Sparse feature contributions are additive in log-odds, not causal explanations.
        names=self.pipe['features'].get_feature_names_out()
        z=self.pipe['features'].transform(d)
        z=z.toarray()[0] if hasattr(z,'toarray') else np.asarray(z)[0]
        contrib=z*self.pipe['model'].coef_[0]
        inds=np.argsort(-abs(contrib))[:8]
        return dict(id=id,domain=r.domain,header=r.header,score=float(r.prob),route='Low score' if r.prob<=self.lo else 'High score' if r.prob>=self.hi else 'Review',
                    profile={k:float(r[k]) for k in FIELDS},contributions=[dict(feature=str(names[i]),log_odds=round(float(contrib[i]),5)) for i in inds if contrib[i]!=0],
                    intercept=float(self.pipe['model'].intercept_[0]),log_odds=float(self.pipe.decision_function(d)[0]))
if __name__=='__main__':
    import json
    print(json.dumps(Lab().benchmark(),indent=2))
