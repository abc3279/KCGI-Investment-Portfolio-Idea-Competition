# 효율적 투자선 몬테카를로 시뮬레이션시 처리 속도 문제로 병렬 처리를 위해 따로 제작. 
# 약 1시간 n분 -> 10분 내외

import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count

# 외부 전역 변수 제거
def simulate_portfolio(args):
    i, monthly_means, monthly_cov, tickers = args

    sectors = [
        [tickers[0]],
        [tickers[1], tickers[2], tickers[3], tickers[4]],
        [tickers[5], tickers[6]],
        [tickers[7], tickers[8], tickers[9]],
        [tickers[10]],
        [tickers[11]]
    ]
    
    weight_per_sectors = [0.3, 0.15, 0.15, 0.15, 0.2, 0.05]
    num_assets = len(tickers)

    w_total = np.zeros(num_assets)

    for j, sector in enumerate(sectors):
        while True:
            indices = [list(tickers).index(t) for t in sector]
            w = np.random.dirichlet(np.ones(len(indices))) * weight_per_sectors[j]
            min_weight = 0.03 if j == 1 else 0.02
            if np.all(w >= min_weight):
                for k, idx in enumerate(indices):
                    w_total[idx] = w[k]
                break

    port_return = np.dot(w_total, monthly_means) * 12
    port_std = np.sqrt(np.dot(w_total.T, np.dot(monthly_cov, w_total))) * np.sqrt(12)
    return port_return, port_std


if __name__ == '__main__':
    np.random.seed(42)

    scenarios = 1000000

    monthly_returns = pd.read_csv('monthly_returns.csv', index_col='date')
    monthly_returns.index = pd.to_datetime(monthly_returns.index)

    tickers = monthly_returns.columns
    monthly_means = monthly_returns.mean().values
    monthly_cov = monthly_returns.cov().values

    # args 튜플을 생성
    args = [(i, monthly_means, monthly_cov, tickers) for i in range(scenarios)]

    with Pool(cpu_count()) as pool:
        results = pool.map(simulate_portfolio, args)

    # 결과 분해
    p_returns, p_stds = zip(*results)

    # 저장 
    np.save('p_returns.npy', p_returns)
    np.save('p_stds.npy', p_stds)
