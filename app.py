from pathlib import Path
import pandas as pd
import joblib
BASE=Path(__file__).resolve().parent
FEATURES=['CTY_NM','SIGNGU_NM','ADSTRD_NM','LDGMNT_TY_NM']
LABELS=['시/도','시군구','행정동','숙박 유형']
def choose(options):
    values={}
    for col,label in zip(FEATURES,LABELS):
        choices=sorted(options[col].unique())
        for i,v in enumerate(choices,1): print(f'{i}. {v}')
        while True:
            try:
                n=int(input(label+' 번호: '))
                if 1<=n<=len(choices): break
            except ValueError: pass
            print('올바른 번호를 입력하세요.')
        values[col]=choices[n-1]; options=options[options[col]==values[col]]
    return pd.DataFrame([values])
def main():
    if not (BASE/'model.joblib').exists():
        print('먼저 python train.py를 실행하세요.'); return
    data=joblib.load(BASE/'model.joblib')
    def predict(): return max(0,float(data['model'].predict(choose(data['options']))[0]))
    print('2021년 7월 12일 표본 기반 추정 가격이며 현재 실시간 가격이 아닙니다.')
    while True:
        print('\n1. 숙박 가격 예측\n2. 여행 숙박 예산 계산\n3. 숙박 조건별 가격 비교\n0. 종료')
        menu=input('메뉴 선택: ')
        if menu=='0': break
        if menu=='1': print(f'예상 가격: {predict():,.0f}원')
        elif menu=='2':
            price=predict()
            try:
                nights=int(input('숙박 일수: ')); rooms=int(input('객실 수: '))
                if min(nights,rooms)<1: raise ValueError
                print(f'예상 예산: {price*nights*rooms:,.0f}원 (동일 일일 요금 가정)')
            except ValueError: print('양의 정수를 입력하세요.')
        elif menu=='3':
            print('첫 번째 조건'); a=predict(); print('두 번째 조건'); b=predict()
            print(f'A: {a:,.0f}원 / B: {b:,.0f}원 / 차이: {abs(a-b):,.0f}원')
        else: print('올바른 메뉴를 선택하세요.')
if __name__=='__main__': main()
