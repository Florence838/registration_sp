#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);a=p.parse_args()
    rows=[]
    for path in a.inputs:
        if path.exists():
            with path.open(newline='',encoding='utf-8') as f: rows.extend(csv.DictReader(f))
    # Later manifests override earlier rows, so targeted retries replace failures.
    merged={}
    for i,row in enumerate(rows):
        merged[(row.get("dataset",""),row.get("sample",""))]=i
    rows=[rows[i] for i in merged.values()]
    fields=sorted({k for r in rows for k in r});a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    data={'inputs':[str(x) for x in a.inputs],'rows':len(rows),'registered':sum(r.get('status')=='ok' for r in rows),'failed':sum(r.get('status')!='ok' for r in rows),'output':str(a.output)}
    a.summary.write_text(json.dumps(data,indent=2),encoding='utf-8');print(json.dumps(data,indent=2))
if __name__=='__main__':main()
