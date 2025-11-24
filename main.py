import pandas as pd
from simul import AgentBasedSimulator
from predict import Predictor

if __name__ == "__main__":
    # -----------------------
    # (1) Load real data (작은 샘플)
    # -----------------------
    df_real = pd.DataFrame({
        "user_id": [0,0,0,1,1,1],
        "year": [2025,2025,2025,2025,2025,2025],
        "month": [4,5,6,4,5,6],
        "retention": [1,1,0,1,0,0],
        "membership": [1,1,0,0,0,1],
        "rev": [10,7,0,5,0,3]
    })

    # -----------------------
    # (2) ABM Simulation
    # -----------------------
    simulator = AgentBasedSimulator(df_real, n_agents=10000)
    simulated_history = simulator.run_simulation(n_months=3)

    # ABM 결과를 DataFrame으로 합치기
    df_simulated = pd.concat([df.assign(month=i+1) for i, df in enumerate(simulated_history)], ignore_index=True)
    
    print("Simulation complete. Example simulated data:")
    print(df_simulated.head())

    # -----------------------
    # (3) LightGBM Prediction
    # -----------------------
    predictor = Predictor(df_simulated)
    model_ret = predictor.train_lightgbm(target="retention")
    model_mem = predictor.train_lightgbm(target="membership")
    model_rev = predictor.train_lightgbm(target="rev")
