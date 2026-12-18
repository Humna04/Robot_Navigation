import heapq, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Robot Navigation AI", page_icon="🤖", layout="wide")
st.title("🤖 Robot Navigation in an Obstacle-Filled Environment")
st.write("Compare **A*** and **Greedy Best-First Search (GBFS)** on a 2D grid.")

MOVES=[(0,1),(1,0),(0,-1),(-1,0)]
def h(a,b,kind):
    dx,dy=abs(a[0]-b[0]),abs(a[1]-b[1])
    return math.sqrt(dx*dx+dy*dy) if kind=="Euclidean" else dx+dy
def neighbors(p,g):
    out=[]
    for dr,dc in MOVES:
        q=(p[0]+dr,p[1]+dc)
        if 0<=q[0]<g.shape[0] and 0<=q[1]<g.shape[1] and not g[q]:
            out.append(q)
    return out
def path_from(parent,node):
    p=[node]
    while node in parent:
        node=parent[node]; p.append(node)
    return p[::-1]
def search(g,start,goal,kind,astar):
    counter=0; frontier=[(h(start,goal,kind),counter,start)]
    parent={}; gs={start:0}; visited=set(); expanded=0; maxfront=1
    while frontier:
        _,_,cur=heapq.heappop(frontier)
        if cur in visited: continue
        visited.add(cur); expanded+=1
        if cur==goal: return path_from(parent,cur),visited,expanded,maxfront
        for nxt in neighbors(cur,g):
            ng=gs[cur]+1
            if nxt not in visited and (not astar or ng<gs.get(nxt,float("inf"))):
                if nxt not in parent or astar:
                    parent[nxt]=cur
                gs[nxt]=ng; counter+=1
                score=ng+h(nxt,goal,kind) if astar else h(nxt,goal,kind)
                heapq.heappush(frontier,(score,counter,nxt))
        maxfront=max(maxfront,len(frontier))
    return None,visited,expanded,maxfront
def make_grid(n,density,seed):
    rng=np.random.default_rng(seed)
    for k in range(100):
        g=rng.random((n,n))<density
        g[0,0]=False; g[-1,-1]=False
        p,_,_,_=search(g,(0,0),(n-1,n-1),"Manhattan",True)
        if p: return g
    return None
def plot(g,start,goal,path,seen,title):
    img=np.zeros((*g.shape,3)); img[:]=[.96,.96,.96]; img[g]=[.16,.18,.22]
    for r,c in seen:
        if (r,c) not in (start,goal) and not g[r,c]: img[r,c]=[.65,.82,.98]
    if path:
        for r,c in path:
            if (r,c) not in (start,goal): img[r,c]=[.25,.75,.48]
    img[start]=[.15,.55,.95]; img[goal]=[.95,.3,.25]
    fig,ax=plt.subplots(figsize=(6,5)); ax.imshow(img)
    ax.set_title(title); ax.set_xticks(np.arange(-.5,g.shape[1],1),minor=True)
    ax.set_yticks(np.arange(-.5,g.shape[0],1),minor=True)
    ax.grid(which="minor",color="white",linewidth=.5)
    ax.tick_params(which="both",bottom=False,left=False,labelbottom=False,labelleft=False)
    fig.tight_layout(); return fig

st.sidebar.header("Grid settings")
n=st.sidebar.slider("Grid size",8,30,18)
density=st.sidebar.slider("Obstacle density (%)",5,35,18)/100
seed=st.sidebar.number_input("Random seed",0,99999,42)
heur=st.sidebar.selectbox("Heuristic",["Manhattan","Euclidean"])
algos=st.sidebar.multiselect("Algorithms",["A*","Greedy Best-First Search"],["A*","Greedy Best-First Search"])
if st.sidebar.button("Generate grid and run",type="primary") or "grid" not in st.session_state:
    with st.spinner("Generating a solvable grid..."):
        st.session_state.grid=make_grid(n,density,int(seed))
    st.session_state.settings=(n,density,int(seed))
if st.session_state.get("settings")!=(n,density,int(seed)):
    st.info("Settings changed. Click **Generate grid and run** to apply them.")
g=st.session_state.grid
if g is None:
    st.error("Could not generate a solvable grid. Reduce obstacle density."); st.stop()
start=(0,0); goal=(n-1,n-1)
st.caption(f"Grid: {n} × {n} | Obstacles: {density:.0%} | Movement: four directions")
if not algos:
    st.warning("Select at least one algorithm."); st.stop()
results={}
for name in algos:
    t0=time.perf_counter()
    p,seen,expanded,mf=search(g,start,goal,heur,name=="A*")
    ms=(time.perf_counter()-t0)*1000
    results[name]={"path":p,"seen":seen,"expanded":expanded,"maxfront":mf,
                   "ms":ms,"cost":len(p)-1 if p else None}
st.subheader("Performance comparison")
rows=[]
cols=st.columns(len(results))
for col,(name,d) in zip(cols,results.items()):
    col.metric(name+" path cost",d["cost"] if d["path"] else "No path")
    col.metric("Nodes expanded",d["expanded"])
    col.metric("Execution time",f'{d["ms"]:.3f} ms')
    rows.append({"Algorithm":name,"Path cost":d["cost"] if d["path"] else "No path",
                 "Nodes expanded":d["expanded"],"Maximum frontier size":d["maxfront"],
                 "Execution time (ms)":round(d["ms"],3)})
st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
st.subheader("Search visualization")
cols=st.columns(len(results))
for col,(name,d) in zip(cols,results.items()):
    with col:
        st.markdown("**"+name+"**")
        fig=plot(g,start,goal,d["path"],d["seen"],"Explored cells and final path")
        st.pyplot(fig); plt.close(fig)
st.subheader("Robot movement")
chosen=st.selectbox("Algorithm for robot",list(results))
p=results[chosen]["path"]
if p:
    step=st.slider("Move robot along path",0,len(p)-1,0)
    fig,ax=plt.subplots(figsize=(6,5))
    img=np.zeros((*g.shape,3)); img[:]=[.96,.96,.96]; img[g]=[.16,.18,.22]
    for r,c in p: img[r,c]=[.25,.75,.48]
    img[start]=[.15,.55,.95]; img[goal]=[.95,.3,.25]
    ax.imshow(img); rr,cc=p[step]
    ax.scatter(cc,rr,s=280,c="orange",edgecolors="black")
    ax.text(cc,rr,"R",ha="center",va="center",weight="bold")
    ax.set_title(f"Robot step {step} of {len(p)-1}")
    ax.set_xticks(np.arange(-.5,n,1),minor=True); ax.set_yticks(np.arange(-.5,n,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=.5)
    ax.tick_params(which="both",bottom=False,left=False,labelbottom=False,labelleft=False)
    st.pyplot(fig); plt.close(fig)
    if step==len(p)-1: st.success("Robot reached the goal!")
else: st.error("No route found.")
st.caption("A*: f(n) = g(n) + h(n) | GBFS: f(n) = h(n)")
