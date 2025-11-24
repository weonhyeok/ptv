import numpy as np
import pandas as pd

class AgentBasedSimulator:
    def __init__(self, init_df, n_agents=10000):
        self.init_df = init_df
        self.n_agents = n_agents
        self.beta = np.array([0.3, 0.8, 0.02])
        self.gamma = np.array([0.1, 1.2, 0.01])
        self.delta = np.array([5.0, 3.0, 2.0])

    def logistic(self, x):
        return 1 / (1 + np.exp(-x))

    def simulate_month(self, df_prev):
        noise = np.random.normal(0, 1, size=len(df_prev))
        util_ret = self.beta[0] + self.beta[1]*df_prev['membership'] + self.beta[2]*df_prev['rev'] + noise
        p_ret = self.logistic(util_ret)
        retention = (np.random.rand(len(df_prev)) < p_ret).astype(int)

        noise = np.random.normal(0, 1, size=len(df_prev))
        util_mem = self.gamma[0] + self.gamma[1]*df_prev['retention'] + self.gamma[2]*df_prev['rev'] + noise
        p_mem = self.logistic(util_mem)
        membership = (np.random.rand(len(df_prev)) < p_mem).astype(int)

        noise = np.random.normal(0, 1, size=len(df_prev))
        rev_next = self.delta[0]*retention + self.delta[1]*membership + self.delta[2]*df_prev['rev'] + noise
        rev_next = np.clip(rev_next, 0, None)

        df_next = df_prev.copy()
        df_next['retention'] = retention
        df_next['membership'] = membership
        df_next['rev'] = rev_next

        # -----------------------------
        # 새로운 feature 랜덤 추가
        # -----------------------------
        n = len(df_next)
        df_next['MBTI_E'] = np.random.randint(0, 2, n)
        df_next['MBTI_N'] = np.random.randint(0, 2, n)
        df_next['MBTI_F'] = np.random.randint(0, 2, n)
        df_next['MBTI_J'] = np.random.randint(0, 2, n)
        df_next['intro_len'] = np.random.randint(10, 301, n)
        df_next['birthyear'] = np.random.randint(1980, 2006, n)
        df_next['religion'] = np.random.choice([0,1,2,3], n)
        df_next['smoke'] = np.random.choice([1,2,3], n)
        df_next['drink'] = np.random.choice([1,2,3], n)
        df_next['first_match_days'] = np.random.randint(1, 31, n)

        return df_next

    def run_simulation(self, n_months=3):
        if self.init_df is not None and not self.init_df.empty:
            df = self.init_df.copy()
            extra_agents = self.n_agents - df['user_id'].nunique()
            if extra_agents > 0:
                df_extra = pd.DataFrame({
                    'user_id': range(df['user_id'].max()+1, df['user_id'].max()+1+extra_agents),
                    'retention': np.random.randint(0,2,extra_agents),
                    'membership': np.random.randint(0,2,extra_agents),
                    'rev': np.random.uniform(0,10,extra_agents)
                })
                df = pd.concat([df, df_extra], ignore_index=True)
        else:
            df = pd.DataFrame({
                'user_id': np.arange(self.n_agents),
                'retention': np.random.randint(0, 2, self.n_agents),
                'membership': np.random.randint(0, 2, self.n_agents),
                'rev': np.random.uniform(0, 10, self.n_agents),
            })

        # 최초 feature 추가
        n = len(df)
        df['MBTI_E'] = np.random.randint(0, 2, n)
        df['MBTI_N'] = np.random.randint(0, 2, n)
        df['MBTI_F'] = np.random.randint(0, 2, n)
        df['MBTI_J'] = np.random.randint(0, 2, n)
        df['intro_len'] = np.random.randint(10, 301, n)
        df['birthyear'] = np.random.randint(1980, 2006, n)
        df['religion'] = np.random.choice([0,1,2,3], n)
        df['smoke'] = np.random.choice([1,2,3], n)
        df['drink'] = np.random.choice([1,2,3], n)
        df['first_match_days'] = np.random.randint(1, 31, n)

        history = [df.copy()]
        for _ in range(n_months):
            df = self.simulate_month(df)
            history.append(df.copy())

        return history
