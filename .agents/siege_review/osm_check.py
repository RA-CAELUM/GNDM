import json, math
import numpy as np
d=json.load(open('/home/sgk/Projects/GNDM/sim/mjcf/data/osm_nvidia_hq.json'))
s=json.load(open('/home/sgk/Projects/GNDM/sim/mjcf/data/nvidia_hq_exterior_spec.json'))
W={e['id']:e for e in d['elements'] if e['type']=='way'}
a=6378137.0; f=1/298.257223563; e2=f*(2-f)
def ecef(lat,lon,h=0):
    la,lo=math.radians(lat),math.radians(lon); N=a/math.sqrt(1-e2*math.sin(la)**2)
    return np.array([(N+h)*math.cos(la)*math.cos(lo),(N+h)*math.cos(la)*math.sin(lo),(N*(1-e2)+h)*math.sin(la)])
def enu(lat,lon,lat0,lon0):
    p=ecef(lat,lon)-ecef(lat0,lon0); la,lo=math.radians(lat0),math.radians(lon0)
    E=np.array([-math.sin(lo),math.cos(lo),0]); Nn=np.array([-math.sin(la)*math.cos(lo),-math.sin(la)*math.sin(lo),math.cos(la)])
    return np.array([E@p,Nn@p])
def ll(way):
    g=W[way]['geometry']; pts=[(q['lat'],q['lon']) for q in g]
    if pts[0]==pts[-1]: pts=pts[:-1]
    return pts
# origin from vertex-mean centroids
c1=np.mean(ll(543998399),axis=0); c2=np.mean(ll(1053138344),axis=0)
o=(c1+c2)/2; print('my origin',o,'spec',s['frame']['origin_lat'],s['frame']['origin_lon'])
lat0,lon0=s['frame']['origin_lat'],s['frame']['origin_lon']
def area(P):
    x,y=P[:,0],P[:,1]; return 0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)
def cent(P):
    x,y=P[:,0],P[:,1]; cr=x*np.roll(y,-1)-np.roll(x,-1)*y; A=0.5*cr.sum()
    return np.array([((x+np.roll(x,-1))*cr).sum(),((y+np.roll(y,-1))*cr).sum()])/(6*A)
out={}
for name,wid,sp in [('endeavor',543998399,s['buildings']['endeavor']['footprint']),('voyager',1053138344,s['buildings']['voyager']['footprint']),('voyager_roof',788287633,s['buildings']['voyager']['roof_outline']),('trellis',1041619428,s['trellis_canopy'])]:
    P=np.array([enu(la,lo,lat0,lon0) for la,lo in ll(wid)])
    A=area(P)
    if A<0: P=P[::-1]; A=-A
    S=np.array(sp['polygon_ccw_m'])
    # match
    dmax=max(min(np.linalg.norm(S-p,axis=1)) for p in P)
    print(name,'n',len(P),len(S),'area',round(A,1),'spec',sp.get('area_m2'),'centroid',cent(P).round(2),'max vertex diff to spec',round(dmax,3))
    out[name]=P.tolist()
json.dump(out,open('/home/sgk/Projects/GNDM/.agents/siege_review/my_polys.json','w'))
