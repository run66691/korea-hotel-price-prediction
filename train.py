import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path(__file__).resolve().parent
FEATURES = ['CTY_NM','SIGNGU_NM','ADSTRD_NM','LDGMNT_TY_NM']
def main():
    df = pd.read_csv(BASE/'hotels.csv', encoding='utf-8-sig')
    df['RESVE_PRC'] = pd.to_numeric(df['RESVE_PRC'], errors='coerce')
    df = df.dropna(subset=FEATURES+['RESVE_PRC']).drop_duplicates()
    df = df[df.RESVE_PRC > 0]
    X, y = df[FEATURES], df.RESVE_PRC
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42)
    models = [('Linear Regression',LinearRegression(),{}),('Random Forest',RandomForestRegressor(random_state=42),{'randomforestregressor__max_depth':[5,10,None],'randomforestregressor__n_estimators':[100,200]}),('Gradient Boosting',GradientBoostingRegressor(random_state=42),{'gradientboostingregressor__max_depth':[2,3],'gradientboostingregressor__n_estimators':[50,100]})]
    results=[]; searches=[]
    for name,model,params in models:
        pipe=make_pipeline(ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore'),FEATURES)]),model)
        search=GridSearchCV(pipe,params,cv=KFold(5,shuffle=True,random_state=42),scoring='neg_mean_absolute_error')
        search.fit(X_train,y_train)
        pred=search.predict(X_test)
        results.append({'model':name,'CV_MAE':-search.best_score_,'R2':r2_score(y_test,pred),'MAE':mean_absolute_error(y_test,pred),'RMSE':np.sqrt(mean_squared_error(y_test,pred))})
        searches.append(search)
    result=pd.DataFrame(results)
    print(result.to_string(index=False))
    result.to_csv(BASE/'results.csv',index=False)
    best=int(result.CV_MAE.idxmin()); print('선택 모델:',result.iloc[best]['model'])
    joblib.dump({'model':searches[best].best_estimator_,'options':X_train.drop_duplicates()},BASE/'model.joblib')
    plt.hist(y,bins=25); plt.xlabel('Reservation price (KRW)'); plt.ylabel('Count'); plt.tight_layout(); plt.savefig(BASE/'price_distribution.png'); plt.close()
    print('모델 저장 완료')
if __name__=='__main__': main()
