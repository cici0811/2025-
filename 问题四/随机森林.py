import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,precision_recall_fscore_support,roc_curve,precision_recall_curve,confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

#设置中文字体
rcParams['font.sans-serif']=['SimHei']#使用黑体
rcParams['axes.unicode_minus']=False#解决负号显示问题

file_path=r"D:\Desktop\数学建模\2025C\附件（女胎）.xlsx"
df=pd.read_excel(file_path)

#处理数值型列的缺失值（中位数填充）
numeric_cols=df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df[col].isnull().any():
        df[col]=df[col].fillna(df[col].median())

#负值取绝对值
for col in numeric_cols:
    df[col]=df[col].apply(lambda x:abs(x) if x<0 else x)

#非整倍体标记为阳性（1），空白为阴性（0）
df["label"]=df["染色体的非整倍体"].apply(lambda x:1 if pd.notna(x) else 0)

#构建"多染色体联合风险得分"（融合21、18、13号染色体Z值）
df["多染色体联合风险得分"]=0.4*df["21号染色体的Z值"]+0.3*df["18号染色体的Z值"]+0.3*df["13号染色体的Z值"]

#计算有效读段比例
df["有效读段比例"]=1-df["重复读段的比例"]-df["被过滤掉读段数的比例"]

#构建GC含量正常范围的二元特征
gc_cols=["13号染色体的GC含量","18号染色体的GC含量","21号染色体的GC含量"]
for col in gc_cols:
    df[f"{col}_正常范围"]=df[col].apply(lambda x:1 if 0.4<=x<=0.6 else 0)

#特征列表
feature_cols=[
    "多染色体联合风险得分",
    "有效读段比例",
    "13号染色体的GC含量_正常范围",
    "18号染色体的GC含量_正常范围",
    "21号染色体的GC含量_正常范围",
    "孕妇BMI",
    "X染色体的Z值"
]

scaler=StandardScaler()
df[feature_cols]=scaler.fit_transform(df[feature_cols])

#划分训练集和测试集
X=df[feature_cols]
y=df["label"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#处理数据不平衡（SMOTE算法）
smote=SMOTE(random_state=42)
X_train_resampled,y_train_resampled=smote.fit_resample(X_train,y_train)

#训练随机森林模型
rf=RandomForestClassifier(n_estimators=200,random_state=42)
rf.fit(X_train_resampled,y_train_resampled)

#模型预测
y_pred_proba=rf.predict_proba(X_test)[:,1]
y_pred=(y_pred_proba>0.3).astype(int)

#模型评估
auc=roc_auc_score(y_test,y_pred_proba)
precision,recall,f1,_=precision_recall_fscore_support(y_test,y_pred,labels=[0,1])
avg_precision=np.average(precision,weights=[np.sum(y_test==0),np.sum(y_test==1)])
avg_recall=np.average(recall,weights=[np.sum(y_test==0),np.sum(y_test==1)])
avg_f1=np.average(f1,weights=[np.sum(y_test==0),np.sum(y_test==1)])

print("AUC:",auc)
print("\n分类效果报告（阈值=0.3）：")
print("类别\t精确率\t召回率\tF1分数\t样本数")
for i,label in enumerate([0,1]):
    cname="正常" if label==0 else "异常"
    print(f"{cname}\t{precision[i]:.3f}\t{recall[i]:.3f}\t{f1[i]:.3f}\t{np.sum(y_test==label)}")
print(f"加权平均\t{avg_precision:.3f}\t{avg_recall:.3f}\t{avg_f1:.3f}\t{len(y_test)}")

#特征重要性
importances=rf.feature_importances_
print("\n特征重要性：")
for f,imp in zip(feature_cols,importances):
    print(f"{f}:{imp:.4f}")

#可视化部分
#ROC曲线
plt.figure(figsize=(8,6))
fpr,tpr,_=roc_curve(y_test,y_pred_proba)
plt.plot(fpr,tpr,color='darkorange',lw=2,label=f'ROC曲线(AUC={auc:.3f})')
plt.plot([0,1],[0,1],color='navy',lw=2,linestyle='--',label='随机猜测')
plt.xlim([0.0,1.0])
plt.ylim([0.0,1.05])
plt.xlabel('假阳性率',fontsize=14)
plt.ylabel('真阳性率',fontsize=14)
plt.title('ROC曲线',fontsize=14)
plt.legend(loc="lower right")
plt.grid(True,alpha=0.3)
plt.show()

#PR曲线
plt.figure(figsize=(8,6))
precision_curve,recall_curve,_=precision_recall_curve(y_test,y_pred_proba)
plt.plot(recall_curve,precision_curve,color='blue',lw=2)
plt.xlabel('召回率',fontsize=14)
plt.ylabel('精确率',fontsize=14)
plt.title('精确率-召回率曲线',fontsize=14)
plt.xlim([0.0,1.0])
plt.ylim([0.0,1.05])
plt.grid(True,alpha=0.3)
plt.show()

#混淆矩阵
plt.figure(figsize=(8,6))
cm=confusion_matrix(y_test,y_pred)
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',
            xticklabels=['预测正常','预测异常'],
            yticklabels=['实际正常','实际异常'])
plt.title('混淆矩阵',fontsize=14)
plt.ylabel('真实标签',fontsize=14)
plt.xlabel('预测标签',fontsize=14)
plt.show()

#特征重要性条形图
plt.figure(figsize=(10,6))
feature_importance_df=pd.DataFrame({
    '特征':feature_cols,
    '重要性':importances
})
plt.xlim(0,feature_importance_df['重要性'].max()*1.15)
feature_importance_df=feature_importance_df.sort_values('重要性',ascending=True)
bars=plt.barh(range(len(feature_importance_df)),feature_importance_df['重要性'],height=0.5,align='center',color='skyblue')
plt.yticks(range(len(feature_importance_df)),feature_importance_df['特征'],fontsize=12)
plt.xlabel('特征重要性',fontsize=14)
plt.title('随机森林特征重要性',fontsize=14)
for i,bar in enumerate(bars):
    width=bar.get_width()
    plt.text(width+0.005,i,f'{width:.4f}',va='center',fontsize=12,fontweight='bold')

plt.tight_layout()
plt.show()