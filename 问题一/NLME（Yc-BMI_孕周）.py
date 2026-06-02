import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt

#设置中文字体
plt.rcParams["font.family"]=["SimHei","Microsoft YaHei","Heiti TC"]
plt.rcParams["axes.unicode_minus"]=False

file_path=r"D:\Desktop\数学建模\2025C\附件（男胎）.xlsx"
df=pd.read_excel(file_path)

woman_col="孕妇代码"
gest_col="检测孕周（天数）"
bmi_col="孕妇BMI"
ycol="Y染色体浓度"

#转换孕周为周数（天数/7）
df=df[[woman_col,gest_col,bmi_col,ycol]].dropna()
df[gest_col]=pd.to_numeric(df[gest_col],errors="coerce")/7.0
df[bmi_col]=pd.to_numeric(df[bmi_col],errors="coerce")

#标准化处理
df["gest_std"]=(df[gest_col]-df[gest_col].mean())/df[gest_col].std()
df["bmi_std"]=(df[bmi_col]-df[bmi_col].mean())/df[bmi_col].std()

df["woman_idx"]=df[woman_col].astype("category").cat.codes

#提取模型输入变量
t=df["gest_std"].values
bmi=df["bmi_std"].values
y=df[ycol].values
woman_idx=df["woman_idx"].values
n_woman=df["woman_idx"].nunique()

#含孕周和BMI效应的Logistic
def logistic_with_bmi(t,bmi,A,k,t0,beta_bmi_A,beta_bmi_k,beta_bmi_t0):
    A=A+beta_bmi_A*bmi
    k=k+beta_bmi_k*bmi
    t0=t0+beta_bmi_t0*bmi
    return A/(1+np.exp(-k*(t-t0)))

#构建含孕周和BMI的NLME模型
if __name__=="__main__":
    with pm.Model() as model:
        #固定效应（群体平均参数）
        A_mean=pm.Normal("A_mean",mu=0.05,sigma=0.05)
        k_mean=pm.Normal("k_mean",mu=0.3,sigma=0.2)
        t0_mean=pm.Normal("t0_mean",mu=18,sigma=5)

        #BMI效应参数（BMI对Logistic参数的影响）
        beta_bmi_A=pm.Normal("beta_bmi_A",mu=0,sigma=0.02)
        beta_bmi_k=pm.Normal("beta_bmi_k",mu=0,sigma=0.1)
        beta_bmi_t0=pm.Normal("beta_bmi_t0",mu=0,sigma=2)

        #随机效应标准差（捕捉孕妇个体差异）
        sigma_A=pm.HalfNormal("sigma_A",0.05)
        sigma_k=pm.HalfNormal("sigma_k",0.2)
        sigma_t0=pm.HalfNormal("sigma_t0",5)

        #个体随机效应（偏移量）
        A_offset=pm.Normal("A_offset",mu=0,sigma=1,shape=n_woman)
        k_offset=pm.Normal("k_offset",mu=0,sigma=1,shape=n_woman)
        t0_offset=pm.Normal("t0_offset",mu=0,sigma=1,shape=n_woman)

        #个体参数（群体均值+随机偏移×标准差）
        A_ind=A_mean+A_offset*sigma_A
        k_ind=k_mean+k_offset*sigma_k
        t0_ind=t0_mean+t0_offset*sigma_t0

        #模型期望（Y染色体浓度预测值，含孕周和BMI影响）
        mu=logistic_with_bmi(
            t,bmi,
            A_ind[woman_idx],
            k_ind[woman_idx],
            t0_ind[woman_idx],
            beta_bmi_A,beta_bmi_k,beta_bmi_t0
        )

        #观测误差
        sigma=pm.HalfNormal("sigma",0.01)

        #观测数据似然
        y_obs=pm.Normal("y_obs",mu=mu,sigma=sigma,observed=y)

        #采样
        trace=pm.sample(
            draws=1000,
            tune=1000,
            target_accept=0.95,
            random_seed=42,
            chains=2,
            cores=1
        )

    #后验预测采样
    ppc=pm.sample_posterior_predictive(trace,model=model,var_names=["y_obs"],random_seed=42)
    y_pp=ppc.posterior_predictive["y_obs"].values

    #构造后验分布字典
    posterior_dict={
        "A_mean":trace.posterior["A_mean"].values,
        "k_mean":trace.posterior["k_mean"].values,
        "t0_mean":trace.posterior["t0_mean"].values,
        "beta_bmi_A":trace.posterior["beta_bmi_A"].values,
        "beta_bmi_k":trace.posterior["beta_bmi_k"].values,
        "beta_bmi_t0":trace.posterior["beta_bmi_t0"].values,
        "sigma_A":trace.posterior["sigma_A"].values,
        "sigma_k":trace.posterior["sigma_k"].values,
        "sigma_t0":trace.posterior["sigma_t0"].values,
        "sigma":trace.posterior["sigma"].values
    }

    #构建ArviZ推理数据
    idata_ppc=az.from_dict(
        posterior=posterior_dict,
        posterior_predictive={"y_obs":y_pp},
        observed_data={"y_obs":y}
    )

    #显著性检验需求
    #参数收敛诊断
    print("\n===参数收敛诊断===")
    print(az.summary(
        idata_ppc,
        var_names=["A_mean","k_mean","t0_mean",
                  "beta_bmi_A","beta_bmi_k","beta_bmi_t0",
                  "sigma","sigma_A","sigma_k","sigma_t0"],
        hdi_prob=0.95
    ))

    #95%后验预测覆盖率（PPC）
    y_obs=y
    lower=np.percentile(y_pp,2.5,axis=(0,1))
    upper=np.percentile(y_pp,97.5,axis=(0,1))
    coverage=np.mean((y_obs>=lower)&(y_obs<=upper))
    print(f"\n95%后验预测覆盖率:{coverage:.4f}")

    #RMSE、MAE
    yhat_mean=y_pp.mean(axis=(0,1))
    rmse=np.sqrt(np.mean((y_obs-yhat_mean)**2))
    mae=np.mean(np.abs(y_obs-yhat_mean))
    print(f"RMSE:{rmse:.6f}")
    print(f"MAE:{mae:.6f}")

    #贝叶斯R²
    var_fit=np.var(yhat_mean)
    var_res=np.mean(np.var(y_pp,axis=(0,1)))
    bayesian_r2=var_fit/(var_fit+var_res)
    print(f"贝叶斯R²:{bayesian_r2:.4f}")

    #可视化
    #残差图
    resid=y_obs-yhat_mean
    plt.figure(figsize=(8,5))
    plt.scatter(yhat_mean,resid,s=10,alpha=0.5,label="残差")
    plt.axhline(0,color="k",linestyle="--",label="零残差线")
    plt.xlabel("预测Y染色体浓度")
    plt.ylabel("残差")
    plt.title("残差与预测值关系")
    plt.legend()
    plt.show()

    #后验预测检查（PPC）
    az.plot_ppc(
        idata_ppc,
        group="posterior",
        data_pairs={"y_obs":"y_obs"}
    )
    handles,_=plt.gca().get_legend_handles_labels()
    plt.legend(
        handles,
        ["后验预测","观测值","后验预测均值"],
        title="图例"
    )
    plt.title("后验预测分布与观测值对比")
    plt.xlabel("Y染色体浓度")
    plt.ylabel("密度")
    plt.show()

    #不同BMI水平下的孕周-浓度关系曲线
    t_grid=np.linspace(min(t),max(t),200)
    bmi_levels=[-1,0,1]#低、中、高BMI（标准化后）
    bmi_labels=["低BMI","平均BMI","高BMI"]
    params={
        "A_mean":trace.posterior["A_mean"].mean().values,
        "k_mean":trace.posterior["k_mean"].mean().values,
        "t0_mean":trace.posterior["t0_mean"].mean().values,
        "beta_bmi_A":trace.posterior["beta_bmi_A"].mean().values,
        "beta_bmi_k":trace.posterior["beta_bmi_k"].mean().values,
        "beta_bmi_t0":trace.posterior["beta_bmi_t0"].mean().values
    }

    plt.figure(figsize=(10,6))
    for i,bmi_val in enumerate(bmi_levels):
        y_pred=logistic_with_bmi(
            t_grid,np.full_like(t_grid,bmi_val),
            params["A_mean"],params["k_mean"],params["t0_mean"],
            params["beta_bmi_A"],params["beta_bmi_k"],params["beta_bmi_t0"]
        )
        t_original=t_grid*df[gest_col].std()+df[gest_col].mean()
        plt.plot(t_original,y_pred,label=bmi_labels[i])
    plt.scatter(df[gest_col],y,s=10,alpha=0.3,label="观测数据")
    plt.axhline(0.04,ls="--",c="blue",label="Y染色体浓度达标线（4%）")
    plt.xlabel("孕周（周）")
    plt.ylabel("Y染色体浓度")
    plt.title("不同BMI水平下Y染色体浓度与孕周的关系")
    plt.legend()
    plt.show()