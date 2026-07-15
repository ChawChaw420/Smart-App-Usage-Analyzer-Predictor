import numpy as np
from hmmlearn import hmm

class AppUsageHMM:
    def __init__(self, n_states=3):
        self.n_states = n_states
        self.model = hmm.MultinomialHMM(n_components=n_states, n_iter=200)
        self.app_to_idx = {}
        self.idx_to_app = {}

    def fit(self, df):
        apps = df["app_name"].unique().tolist()
        self.app_to_idx = {app: i for i, app in enumerate(apps)}
        self.idx_to_app = {i: app for app, i in self.app_to_idx.items()}

        obs_sequence = df["app_name"].map(self.app_to_idx).values.reshape(-1, 1)
        self.model.fit(obs_sequence)

    def predict_next_app(self, last_app):
        if last_app not in self.app_to_idx:
            return "Unknown"

        last_idx = np.array([[self.app_to_idx[last_app]]])
        _, state = self.model.decode(last_idx)

        next_state_probs = self.model.transmat_[state[0]]
        next_state = np.argmax(next_state_probs)

        emission_probs = self.model.emissionprob_[next_state]
        next_app_idx = np.argmax(emission_probs)

        return self.idx_to_app[next_app_idx]