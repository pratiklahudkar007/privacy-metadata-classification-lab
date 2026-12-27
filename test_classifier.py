import unittest,json
from fastapi.testclient import TestClient
from classifier import fixture,evaluate,pick,Lab
from app import app,lab
class Rules(unittest.TestCase):
    def test_split(self):
        d=fixture();s=[set(d[d.split==k].domain) for k in ['train','validation','test']]
        self.assertFalse(s[0]&s[1] or s[1]&s[2] or s[0]&s[2]);self.assertEqual(len(d),2900)
    def test_policy(self):
        r=evaluate([1,0,1,0],[.1,.2,.9,.95],.2,.8)
        self.assertEqual(r['false_clear'],1);self.assertEqual(r['false_restrict'],1);self.assertEqual(r['review'],0)
    def test_boundary(self):self.assertEqual(evaluate([0,1,1],[.15,.525,.3],.15,.525)['review'],1)
    def test_invalid(self):
        with self.assertRaises(ValueError):evaluate([0],[.1],.9,.1)
    def test_select(self):
        lo,hi,m=pick(lab.val.label,lab.val.prob)
        self.assertEqual((lo,hi),(lab.lo,lab.hi));self.assertLessEqual(lab.val_metrics['false_clear_rate'],.05);self.assertLessEqual(lab.val_metrics['false_restrict_rate'],.08)
    def test_transfer_failure_visible(self):
        b=lab.benchmark();self.assertGreater(b['test_policy']['false_clear_rate'],.05)
        self.assertLess(b['test_policy']['false_clear'],b['forced_half']['false_clear'])
    def test_benchmark(self):
        with open('benchmark_results.json') as f:b=json.load(f)
        self.assertEqual(b,lab.benchmark())
    def test_queue_partition(self):
        self.assertEqual(sum(lab.queue(route=r)['total'] for r in ['Low score','Review','High score']),len(lab.test))
    def test_profile(self):
        case=lab.queue()['rows'][0];d=lab.detail(case['id'])
        self.assertEqual(d['header'],case['header']);self.assertNotIn('label',d)
        self.assertAlmostEqual(float(d['score']),float(case['score']),places=4)
    def test_auc(self):self.assertGreater(lab.benchmark()['profile_plus_header']['auc'],lab.benchmark()['header_only']['auc'])
class API(unittest.TestCase):
    def setUp(self):self.c=TestClient(app)
    def tearDown(self):self.c.close()
    def test_assets(self):
        for p in ['/','/style.css','/ui.js']:self.assertEqual(self.c.get(p).status_code,200)
    def test_filters(self):
        r=self.c.get('/api/queue?domain=claims&route=Review&limit=3').json()
        self.assertEqual(len(r['rows']),3);self.assertTrue(all(x['domain']=='claims' and x['route']=='Review' for x in r['rows']))
    def test_bad(self):self.assertEqual(self.c.get('/api/queue?limit=1000').status_code,422)
    def test_case(self):
        row=self.c.get('/api/queue?limit=1').json()['rows'][0]
        self.assertEqual(self.c.get('/api/cases/'+row['id']).status_code,200)
        self.assertEqual(self.c.get('/api/cases/NOT_FOUND').status_code,404)
    def test_benchmark_endpoint(self):self.assertEqual(self.c.get('/api/benchmark').json()['test'],700)
if __name__=='__main__':unittest.main()
