from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import FileResponse
from pathlib import Path
from typing import Literal
from classifier import Lab
ROOT=Path(__file__).parent
app=FastAPI(title='Privacy Metadata Classification Lab',version='1.0')
lab=Lab();metrics=lab.benchmark()
@app.get('/')
def home():return FileResponse(ROOT/'index.html')
@app.get('/style.css')
def css():return FileResponse(ROOT/'style.css',media_type='text/css')
@app.get('/ui.js')
def js():return FileResponse(ROOT/'ui.js',media_type='text/javascript')
@app.get('/api/benchmark')
def bench():return metrics
@app.get('/api/queue')
def queue(domain:Literal['','logistics','claims']='',route:Literal['','Low score','High score','Review']='',limit:int=Query(50,ge=1,le=100),offset:int=Query(0,ge=0)):
    return lab.queue(domain,route,limit,offset)
@app.get('/api/cases/{case_id}')
def case(case_id:str):
    try:return lab.detail(case_id)
    except KeyError:raise HTTPException(404,'Unknown case')
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8015)
