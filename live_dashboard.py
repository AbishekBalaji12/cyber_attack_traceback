import random
import datetime
from dash import Dash, html, dcc
from dash.dependencies import Input, Output
import plotly.express as px
import pandas as pd

# --- Mock Data Generator ---
def generate_mock_detections(count=50):
    attack_types = ['Normal', 'DoS', 'Exploits', 'Fuzzers', 'Reconnaissance', 'Generic', 'Analysis', 'Backdoor', 'Shellcode', 'Worms']
    protocols = ['tcp', 'udp', 'icmp']
    services = ['http', 'ftp', 'ssh', 'dns', '-']
    states = ['FIN', 'CON', 'INT', 'REQ']
    now = datetime.datetime.now()

    detections = []
    for i in range(count):
        detections.append({
            "timestamp": now - datetime.timedelta(minutes=i),
            "prediction": random.choice(attack_types),
            "proto": random.choice(protocols),
            "service": random.choice(services),
            "state": random.choice(states),
            "spkts": random.randint(1, 100),
            "dpkts": random.randint(1, 100)
        })
    return pd.DataFrame(detections)

def generate_mock_logs(count=30):
    keywords = ['sudo', 'authentication', 'failed', 'invalid', 'login']
    now = datetime.datetime.now()
    logs = []
    for i in range(count):
        kw = random.choice(keywords)
        logs.append({
            "timestamp": now - datetime.timedelta(seconds=i * 45),
            "alert": f"Suspicious log: {kw}"
        })
    return pd.DataFrame(logs)

# --- App Initialization ---
app = Dash(__name__)
app.title = "Cybersecurity IDS Dashboard"
app.css.config.serve_locally = True

# --- Layout ---
app.layout = html.Div(
    style={"backgroundColor": "#0D1117", "color": "#F3F4F6", "minHeight": "100vh", "padding": "20px"},
    children=[
        html.Div([
            html.H1("Cybersecurity IDS Dashboard", style={"color": "#3B82F6"}),
            html.P("Real-time Network Intrusion Detection System", style={"color": "#9CA3AF"}),
            html.Button("Refresh Data", id="refresh-btn", n_clicks=0,
                        style={"backgroundColor": "#2563EB", "color": "white", "padding": "10px 15px",
                               "border": "none", "borderRadius": "8px", "cursor": "pointer"}),
        ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"}),

        html.Div(id="stats-cards", style={"display": "grid", "gridTemplateColumns": "repeat(4, 1fr)", "gap": "20px", "marginTop": "20px"}),

        html.Div([
            html.Div([dcc.Graph(id="attack-types-chart")], style={"flex": 1, "backgroundColor": "#1F2937", "padding": "20px", "borderRadius": "10px"}),
            html.Div([dcc.Graph(id="protocol-chart")], style={"flex": 1, "backgroundColor": "#1F2937", "padding": "20px", "borderRadius": "10px"})
        ], style={"display": "flex", "gap": "20px", "marginTop": "30px"}),

        html.Div([
            dcc.Graph(id="timeline-chart", style={"backgroundColor": "#1F2937", "padding": "20px", "borderRadius": "10px"})
        ], style={"marginTop": "30px"}),

        html.Div([
            html.Div(id="recent-detections", style={"flex": 1, "backgroundColor": "#1F2937", "padding": "20px", "borderRadius": "10px"}),
            html.Div(id="system-logs", style={"flex": 1, "backgroundColor": "#1F2937", "padding": "20px", "borderRadius": "10px"})
        ], style={"display": "flex", "gap": "20px", "marginTop": "30px"}),

        html.Div([
            html.P("Powered by UNSW-NB15 Dataset • MongoDB • Random Forest ML", style={"color": "#6B7280", "textAlign": "center"}),
            html.P("Dashboard auto-refreshes every 30 seconds", style={"color": "#6B7280", "textAlign": "center"})
        ], style={"marginTop": "30px"})
    ]
)

# --- Callbacks ---
@app.callback(
    [Output("stats-cards", "children"),
     Output("attack-types-chart", "figure"),
     Output("protocol-chart", "figure"),
     Output("timeline-chart", "figure"),
     Output("recent-detections", "children"),
     Output("system-logs", "children")],
    [Input("refresh-btn", "n_clicks")]
)
def update_dashboard(n_clicks):
    df = generate_mock_detections(60)
    logs_df = generate_mock_logs(30)

    # --- Stats ---
    attack_counts = df['prediction'].value_counts()
    total_detections = len(df)
    total_alerts = len(logs_df)
    threat_types = len(attack_counts)
    active_monitors = 3

    stats_cards = [
        html.Div([
            html.P("Total Detections", style={"color": "#9CA3AF"}),
            html.H2(total_detections, style={"color": "#3B82F6"})
        ], style={"backgroundColor": "#111827", "padding": "20px", "borderRadius": "10px"}),

        html.Div([
            html.P("System Alerts", style={"color": "#9CA3AF"}),
            html.H2(total_alerts, style={"color": "#F59E0B"})
        ], style={"backgroundColor": "#111827", "padding": "20px", "borderRadius": "10px"}),

        html.Div([
            html.P("Threat Types", style={"color": "#9CA3AF"}),
            html.H2(threat_types, style={"color": "#EF4444"})
        ], style={"backgroundColor": "#111827", "padding": "20px", "borderRadius": "10px"}),

        html.Div([
            html.P("Active Monitors", style={"color": "#9CA3AF"}),
            html.H2(active_monitors, style={"color": "#22C55E"})
        ], style={"backgroundColor": "#111827", "padding": "20px", "borderRadius": "10px"})
    ]

    # --- Attack Type Chart ---
    fig_attack = px.bar(
        x=attack_counts.index, y=attack_counts.values,
        labels={'x': 'Attack Type', 'y': 'Count'},
        title="Attack Type Distribution",
        color=attack_counts.values, color_continuous_scale='Bluered'
    )
    fig_attack.update_layout(template="plotly_dark", paper_bgcolor="#1F2937", plot_bgcolor="#1F2937")

    # --- Protocol Pie Chart ---
    proto_counts = df['proto'].value_counts().reset_index()
    proto_counts.columns = ['Protocol', 'Count']
    fig_proto = px.pie(proto_counts, names='Protocol', values='Count', title="Protocol Distribution",
                       color_discrete_sequence=px.colors.sequential.RdBu)
    fig_proto.update_layout(template="plotly_dark", paper_bgcolor="#1F2937")

    # --- Time Series ---
    df['is_threat'] = df['prediction'].apply(lambda x: 1 if x != 'Normal' else 0)
    timeline = df.groupby(df['timestamp'].dt.strftime("%H:%M"))['is_threat'].sum().reset_index()
    fig_timeline = px.line(timeline, x='timestamp', y='is_threat', title="Threat Activity Timeline",
                           labels={'timestamp': 'Time', 'is_threat': 'Threats Detected'})
    fig_timeline.update_layout(template="plotly_dark", paper_bgcolor="#1F2937")

    # --- Recent Detections ---
    det_rows = []
    for _, row in df.tail(10).iterrows():
        det_rows.append(html.Tr([
            html.Td(row['timestamp'].strftime("%H:%M:%S")),
            html.Td(row['prediction']),
            html.Td(row['proto'].upper())
        ]))
    recent_detections = html.Div([
        html.H3("Recent Detections", style={"marginBottom": "10px"}),
        html.Table([
            html.Thead(html.Tr([html.Th("Time"), html.Th("Type"), html.Th("Protocol")])),
            html.Tbody(det_rows)
        ], style={"width": "100%", "color": "#D1D5DB"})
    ])

    # --- System Logs ---
    log_rows = []
    for _, row in logs_df.tail(10).iterrows():
        log_rows.append(html.Tr([
            html.Td(row['timestamp'].strftime("%H:%M:%S")),
            html.Td(row['alert'])
        ]))
    system_logs = html.Div([
        html.H3("System Log Alerts", style={"marginBottom": "10px"}),
        html.Table([
            html.Thead(html.Tr([html.Th("Time"), html.Th("Alert")])),
            html.Tbody(log_rows)
        ], style={"width": "100%", "color": "#D1D5DB"})
    ])

    return stats_cards, fig_attack, fig_proto, fig_timeline, recent_detections, system_logs


# --- Run App ---
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=True)
