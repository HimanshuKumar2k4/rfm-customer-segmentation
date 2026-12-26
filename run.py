"""Reproducible portfolio case studies; all records are synthetic, not employer data."""
from pathlib import Path
import json, sqlite3, html
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"; OUT=ROOT/"outputs"
def save(df,name):
    df.to_csv(OUT/f"{name}.csv",index=False)

def make_sales():
    rng=np.random.default_rng(124)
    products={"Electronics":(3400,2100),"Home":(1100,600),"Fashion":(800,430),"Grocery":(350,240)}
    rows=[]
    for order in range(1,3001):
        date=pd.Timestamp("2025-01-01")+pd.Timedelta(days=int(rng.integers(365)))
        region=rng.choice(["North","South","East","West"],p=[.31,.27,.18,.24])
        customer=int(rng.integers(1,701))
        status=rng.choice(["Completed","Refunded","Cancelled"],p=[.91,.05,.04])
        for line in range(1,int(rng.integers(2,5))):
            cat=rng.choice(list(products)); price,cost=products[cat]
            rows.append((order,line,date.date().isoformat(),customer,region,cat,int(rng.integers(1,5)),price,cost,float(rng.choice([0,.05,.10,.15])),status))
    return pd.DataFrame(rows,columns=["order_id","line_id","order_date","customer_id","region","category","quantity","unit_price","unit_cost","discount","status"])

def clean_sales(raw):
    df=raw.drop_duplicates(["order_id","line_id"]).copy()
    if df.isna().any().any() or (df.quantity<=0).any() or not df.discount.between(0,1).all():
        raise ValueError("Invalid sales fields")
    df["revenue"]=np.where(df.status.eq("Completed"),df.quantity*df.unit_price*(1-df.discount),0.)
    df["gross_profit"]=np.where(df.status.eq("Completed"),df.revenue-df.quantity*df.unit_cost,0.)
    df["month"]=pd.to_datetime(df.order_date).dt.strftime("%Y-%m")
    return df

def segment(df):
    c=df[df.status.eq("Completed")].copy()
    c["order_date"]=pd.to_datetime(c.order_date)
    ref=pd.Timestamp("2026-01-01")
    rfm=c.groupby("customer_id",as_index=False).agg(last_order=("order_date","max"),frequency=("order_id","nunique"),monetary=("revenue","sum"))
    rfm["recency"]=(ref-rfm.last_order).dt.days
    features=["recency","frequency","monetary"]
    x=StandardScaler().fit_transform(np.log1p(rfm[features]))
    scores=[]
    for k in range(2,7):
        km=KMeans(n_clusters=k,n_init=20,random_state=42).fit(x)
        scores.append((k,float(silhouette_score(x,km.labels_)),float(km.inertia_)))
    best=max(scores,key=lambda v:v[1])[0]
    rfm["cluster"]=KMeans(n_clusters=best,n_init=20,random_state=42).fit_predict(x)
    summary=rfm.groupby("cluster",as_index=False).agg(customers=("customer_id","size"),avg_recency=("recency","mean"),avg_frequency=("frequency","mean"),avg_spend=("monetary","mean"),total_revenue=("monetary","sum"))
    summary=summary.round(2)
    # Stable descriptive labels based on rank, not unsupported claims about people.
    summary["segment"]=["Segment "+str(i+1) for i in summary.cluster]
    save(rfm,"customer_rfm");save(summary,"segment_summary")
    score_frame=pd.DataFrame(scores,columns=["clusters","silhouette","inertia"]);save(score_frame,"segment_model_selection")
    return {"customers":len(rfm),"clusters":best,"silhouette":round(max(v[1] for v in scores),3)},summary,score_frame

def chart(df,x,y,title,filename,kind="bar"):
    fig,ax=plt.subplots(figsize=(9,4.4));fig.patch.set_facecolor("#f7fafc");ax.set_facecolor("#f7fafc")
    if kind=="line":ax.plot(df[x].astype(str),df[y],marker="o",color="#137f82",linewidth=2.4)
    else:ax.bar(df[x].astype(str),df[y],color="#137f82",width=.55)
    ax.set_title(title,loc="left",weight="bold",pad=12);ax.spines[["top","right","left"]].set_visible(False);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    ax.tick_params(axis="x",rotation=25 if len(df)>7 else 0);fig.tight_layout();fig.savefig(OUT/filename,dpi=150);plt.close(fig)

def main():
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    raw=make_sales()
    df=clean_sales(raw)
    raw.to_csv(DATA/'sales.csv',index=False)
    metrics,summary,scores=segment(df)
    chart(summary,"segment","avg_spend","Average customer revenue by segment (INR)","segments.png")
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))

if __name__=="__main__":main()
