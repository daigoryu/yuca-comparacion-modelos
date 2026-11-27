import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
U=''  # carpeta donde estan los JSON (vacio = carpeta actual)
C=['cbb','cbsd','cgm','cmd','healthy']
E={n:json.load(open(U+f+'_test.json')) for n,f in [('E1 MobileNetV2','e1_mobilenetv2'),('E3 ResNet50','e3_resnet50')]}
for n,r in E.items():
    M=np.array(r['matriz_confusion']); tp=np.diag(M)
    rec=tp/M.sum(1); pre=tp/M.sum(0); f1=2*tp/(M.sum(0)+M.sum(1))
    assert M.sum()==1885
    assert np.isclose(tp.sum()/M.sum(),r['accuracy']) and np.isclose(f1.mean(),r['macro_f1'])
    assert np.allclose(rec,[r['recall_por_clase'][c] for c in C]) and np.allclose(f1,[r['f1_por_clase'][c] for c in C])
    h=r['historia']; b=int(np.argmin(h['val_loss']))
    print(n,'OK | soporte',M.sum(1),'| precision',pre.round(3),'| mejor época',b+1,h['val_loss'][b],h['val_accuracy'][b])
fig,ax=plt.subplots(1,3,figsize=(16,4.8),gridspec_kw={'width_ratios':[1.5,1,1]})
x=np.arange(len(C))
for i,(n,r) in enumerate(E.items()):
    b=ax[0].bar(x+(i-.5)*.38,[r['f1_por_clase'][c] for c in C],.38,label=n)
    ax[0].bar_label(b,fmt='%.2f',fontsize=8)
ax[0].set_xticks(x,C); ax[0].set_ylim(0,1); ax[0].set_ylabel('F1'); ax[0].set_title('F1 por clase (test)'); ax[0].legend(loc='upper left')
for a,(n,r) in zip(ax[1:],E.items()):
    M=np.array(r['matriz_confusion']); P=M/M.sum(1,keepdims=True)
    a.imshow(P,cmap='Blues',vmin=0,vmax=1)
    for i in range(5):
        for j in range(5): a.text(j,i,M[i,j],ha='center',va='center',color='white' if P[i,j]>.5 else 'black',fontsize=9)
    a.set_xticks(x,C,rotation=45); a.set_yticks(x,C); a.set_xlabel('Predicción'); a.set_ylabel('Real'); a.set_title(n)
plt.tight_layout(); plt.savefig('comparacion_e1_e3.png',dpi=150,bbox_inches='tight')
