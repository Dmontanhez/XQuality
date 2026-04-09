import pandas as pd
import numpy as np
np.random.seed(42)
n = 1000
data = {
    'data': pd.date_range('2023-01-01', periods=n, freq='H'),
    'produto_id': np.random.randint(1, 100, n),
    'defect_type': np.random.choice(['Scratch', 'Dente', 'Pintura', 'OK'], n, p=[0.2, 0.15, 0.1, 0.55]),
    'severity': np.random.randint(1, 5, n),
    'process_phase': np.random.choice(['Montagem', 'Teste', 'Embalagem'], n),
    'defect_history': np.random.randint(0, 11, n),
    'has_defect': np.random.choice([0, 1], n, p=[0.7, 0.3])
}
df = pd.DataFrame(data)
df.to_csv('sample_quality_data.csv', index=False)
print("CSV gerado em data/!")