import csv
import json
import random
from statistics import median, mean
from time import perf_counter
from math import dist
from mapf import Grid

def cases():
    r = random.Random(44)
    for j in range(160):
        cells = r.sample(range(12),10)
        rows = [''.join('.' if i in cells else '#' for i in range(z,z+4))
                for z in range(0,12,4)]
        yield j, Grid(rows,cells[:3],cells[3:6],7)

def hv(points):
    # Union of boxes with integer corners, reference (8,22,4).
    return sum(4-min((r for a,b,r in points if a <= x and b <= y),default=4)
               for x in range(8) for y in range(22))

def igd(ref, front):
    def norm(p):
        return [v/s for v,s in zip(p,(7,21,3))]
    return mean(min(dist(norm(p),norm(q)) for q in front) for p in ref)

def run():
    data, plans = [], []
    for j, a in cases():
        for multi in (False, True):
            methods = dict(PP=lambda:a.priority(multi), B1=lambda:a.joint(multi,1),
                           B8=lambda:a.joint(multi,8), DP=lambda:a.joint(multi))
            times = {m:[] for m in methods}
            results = {}
            names = list(methods)
            for rep in range(3):
                for m in names[rep:]+names[:rep]:
                    start = perf_counter()
                    f = methods[m]()
                    times[m].append(1000*(perf_counter()-start))
                    if rep:
                        assert results[m] == f
                    results[m] = f
            ref = results['DP']
            for m,f in results.items():
                for point,paths in f.items():
                    assert a.check(paths)[:len(point)] == point
                    assert any(all(x <= y for x,y in zip(p,point)) for p in ref)
                plans.append(dict(case=j,lab=5+multi,method=m,rows=a.rows,T=a.T,
                                  starts=a.s,goals=a.g,base=a.base,
                                  solutions=[dict(score=k,paths=v) for k,v in sorted(f.items())]))
                data.append(dict(case=j,lab=5+multi,method=m,feasible=int(bool(ref)),
                                 success=int(bool(f)),ms=median(times[m]),points=len(f),
                                 M=min(f)[0] if f else '',optimal=int(bool(ref) and f.keys()==ref.keys()),
                                 HV_ratio=hv(f)/hv(ref) if multi and ref else '',
                                 IGD=igd(ref,f) if multi and f else ''))
    with open('results.csv','w',newline='') as fp:
        out = csv.DictWriter(fp,fieldnames=data[0])
        out.writeheader()
        out.writerows(data)
    with open('plans.json','w') as fp:
        json.dump(plans,fp)
    for lab in (5,6):
        for m in methods:
            a = [r for r in data if r['lab']==lab and r['method']==m and r['feasible']]
            ok = [r for r in a if r['success']]
            print(lab,m,len(ok),len(a),sum(r['optimal'] for r in a),
                  round(median(r['ms'] for r in a),4),
                  (mean(r['HV_ratio'] for r in a),mean(r['IGD'] for r in ok)) if lab==6
                  else mean(r['M'] for r in ok))
    print('Multiple points',sum(r['points']>1 and r['method']=='DP' for r in data))
    common = [j for j in range(160) if all(r['success'] for r in data if r['lab']==5 and r['case']==j)]
    print('Common',len(common),{m:sum(r['M'] for r in data if r['case'] in common
                                      and r['method']==m and r['lab']==5) for m in methods})

if __name__ == '__main__':
    run()
