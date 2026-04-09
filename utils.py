import pandas as pd
import plotly.graph_objects as go

def calculate_cpk(severity):
    mean = severity.mean()
    std = severity.std()
    if std == 0:
        return 0.0
    usl = mean + 3 * std
    lsl = mean - 3 * std
    return min((usl - mean) / (3 * std), (mean - lsl) / (3 * std))

def calculate_ppm(data):
    total = len(data)
    defects = len(data[data['severity'] > 2])
    return (defects / total) * 1000000 if total > 0 else 0

def generate_pareto_chart(data):
    if 'defect_type' not in data.columns:
        return go.Figure().add_annotation(text="Sem coluna 'defect_type'")
    counts = data['defect_type'].value_counts()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=counts.index, y=counts.values, name='Defeitos'))
    fig.add_trace(go.Scatter(x=counts.index, y=counts.cumsum() / counts.sum() * 100, mode='lines+markers', name='Cumulativo %', yaxis='y2'))
    fig.update_layout(
        yaxis2=dict(overlaying='y', side='right', title='% Cumulativo'),
        title='Gráfico Pareto de Defeitos'
    )
    return fig