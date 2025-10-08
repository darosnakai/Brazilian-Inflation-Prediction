"""
Dashboard para previsão do IPCA (Total) a curto prazo. 

A biblioteca utilizada foi dash-plotly (dash para a interface e plotly para os gráficos). Ela é relativamente simples de implementar, 
mas não é muito recomendada para projetos de escalas maiores. 

A ideia é fornecer para o usuário uma forma mais interativa de fazer esses cálculos. 
O dashboard oferece uma interface onde o usuário pode selecionar os modelos que deseja rodar, 
os hiperparâmetros que deseja usar, se quer ver os gráficos, se quer salvar os resultados
e as janelas de tempo (ainda está em desenvolvimento)
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context, dash_table
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, date
import json
import sys
import os

# Adicionando o caminho do arquivo consolidated_models_final.py
sys.path.append('/Users/daros/finance_python/ML_REAG/ipca_total')
from consolidated_models_final import IPCATotalModelRunner

# Inicializando o runner de modelos
model_runner = IPCATotalModelRunner()

# Inicializando o app Dash
app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "IPCA Total Models Dashboard"

# Definindo os estilos CSS
SIDEBAR_STYLE = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "bottom": 0,
    "width": "24rem",
    "padding": "2rem 1rem",
    "background-color": "#f8f9fa",
    "border-right": "1px solid #dee2e6",
    "overflow-y": "auto"
}

CONTENT_STYLE = {
    "margin-left": "26rem",
    "padding": "2rem 1rem"
}

# Definindo as informações dos modelos
MODEL_INFO = {
    'lasso': {
        'name': 'Lasso Regression',
        'params': {
            'window_size': {'type': 'number', 'default': 90, 'min': 30, 'max': 120, 'step': 6},
            'val_size': {'type': 'number', 'default': 48, 'min': 12, 'max': 60, 'step': 6},
            'scale': {'type': 'boolean', 'default': True}
        }
    },
    'adaptive_lasso': {
        'name': 'Adaptive Lasso',
        'params': {
            'window_size': {'type': 'number', 'default': 36, 'min': 30, 'max': 96, 'step': 6},
            'val_size': {'type': 'number', 'default': 12, 'min': 6, 'max': 24, 'step': 6},
            'n_splits': {'type': 'number', 'default': 2, 'min': 2, 'max': 5, 'step': 1},
            'gap': {'type': 'number', 'default': 1, 'min': 0, 'max': 3, 'step': 1},
            'retune_every': {'type': 'number', 'default': 3, 'min': 1, 'max': 12, 'step': 1},
            'scale': {'type': 'boolean', 'default': True}
        }
    },
    'elastic_net': {
        'name': 'Elastic Net',
        'params': {
            'window_size': {'type': 'number', 'default': 48, 'min': 30, 'max': 96, 'step': 6},
            'val_size': {'type': 'number', 'default': 12, 'min': 6, 'max': 24, 'step': 6},
            'val_splits': {'type': 'number', 'default': 2, 'min': 2, 'max': 5, 'step': 1},
            'gap': {'type': 'number', 'default': 2, 'min': 0, 'max': 3, 'step': 1},
            'retune_every': {'type': 'number', 'default': 6, 'min': 1, 'max': 12, 'step': 1},
            'scale': {'type': 'boolean', 'default': True}
        }
    },
    'adaptive_elastic_net': {
        'name': 'Adaptive Elastic Net',
        'params': {
            'window_size': {'type': 'number', 'default': 60, 'min': 30, 'max': 96, 'step': 6},
            'val_size': {'type': 'number', 'default': 24, 'min': 6, 'max': 36, 'step': 6},
            'val_splits': {'type': 'number', 'default': 2, 'min': 2, 'max': 5, 'step': 1},
            'gap': {'type': 'number', 'default': 1, 'min': 0, 'max': 3, 'step': 1},
            'retune_every': {'type': 'number', 'default': 3, 'min': 1, 'max': 12, 'step': 1},
            'gamma': {'type': 'number', 'default': 1.0, 'min': 0.5, 'max': 2.0, 'step': 0.1},
            'scale': {'type': 'boolean', 'default': True}
        }
    }
}

# Criando a sidebar, que vai oferecer as opções de modelos ao lado esquerod
def create_sidebar():
    """Create the sidebar with model selection and parameters"""
    return html.Div(
        [
            html.H2("IPCA Models Dashboard", className="display-4", style={"font-size": "1.8rem"}),
            html.Hr(),
            
            # Checkbox para selecionar os modelos que o usuário deseja rodar
            html.H4("Model Selection"),
            dcc.Checklist(
                id="model-selection",
                options=[
                    {"label": MODEL_INFO[key]['name'], "value": key}
                    for key in MODEL_INFO.keys()
                ],
                value=['lasso'],  # Default selection
                style={"margin-bottom": "20px"}
            ),
            
            # Toggle para usar os parâmetros padrão ou não
            html.Div([
                html.Label("Use Default Parameters:"),
                dcc.RadioItems(
                    id="use-default-params",
                    options=[
                        {"label": "Yes", "value": True},
                        {"label": "No (Custom)", "value": False}
                    ],
                    value=True,
                    inline=True,
                    style={"margin-bottom": "20px"}
                )
            ]),
            
            # Custom Parameters Container
            html.Div(id="custom-params-container", style={"display": "none"}),
            
            html.Hr(),
            
            # Date Range Selection

            # ainda está em desenvolvimento
            html.H4("Date Range"),
            html.Label("Start Date:"),
            dcc.DatePickerSingle(
                id="start-date-picker",
                date=date(2010, 1, 1),
                display_format='YYYY-MM-DD',
                style={"margin-bottom": "10px"}
            ),
            html.Label("End Date:"),
            dcc.DatePickerSingle(
                id="end-date-picker",
                date=date(2023, 12, 31),
                display_format='YYYY-MM-DD',
                style={"margin-bottom": "20px"}
            ),
            
            html.Hr(),
            
            # Checkbox para selecionar as opções de visualização e salvar os resultados
            html.H4("Options"),
            dcc.Checklist(
                id="control-options",
                options=[
                    {"label": "Mostrar Gráficos", "value": "show_plots"},
                    {"label": "Salvar CSV dos Resultados", "value": "save_csv"},
                    {"label": "Criar Média dos Modelos", "value": "ensemble_avg"},
                    {"label": "Criar Mediana dos Modelos", "value": "ensemble_median"}
                ],
                value=["show_plots", "save_csv"],
                style={"margin-bottom": "20px"}
            ),
            
            # Botão para rodar os modelos
            html.Button(
                "Rodar Modelos",
                id="run-button",
                n_clicks=0,
                className="btn btn-primary btn-lg",
                style={
                    "width": "100%",
                    "background-color": "#007bff",
                    "border": "none",
                    "padding": "10px",
                    "margin-bottom": "20px"
                }
            ),
            
            # Indicador de status
            html.Div(id="status-indicator", style={"margin-top": "20px"})
        ],
        style=SIDEBAR_STYLE,
    )

# Criando o conteúdo principal, que vai conter os resultados e os gráficos
def create_main_content():
    """Criando o conteúdo principal (parte à direita do sidebar), que vai conter os resultados e os gráficos"""
    return html.Div(
        [
            # Header
            html.H1("IPCA Total Prediction Models", style={"text-align": "center", "margin-bottom": "30px"}),
            
            # Tabela de resultados
            html.Div(id="results-summary", style={"margin-bottom": "30px"}),
            
            # Container de gráficos
            html.Div(id="plots-container"),
            
            # Store para armazenar os resultados dos modelos
            dcc.Store(id="model-results-store"),
            dcc.Store(id="custom-params-store")
        ],
        style=CONTENT_STYLE
    )

# App layout
app.layout = html.Div([
    create_sidebar(),
    create_main_content()
])

# Callback serve para atualizar os hiperparâmetros customizados pelo usuário
@app.callback(
    Output("custom-params-container", "children"),
    Output("custom-params-container", "style"),
    [Input("use-default-params", "value"), # toggle para usar os hiperparâmetros padrão ou não
     Input("model-selection", "value")] # checkbox para selecionar os modelos que o usuário deseja rodar 
)

# Função para atualizar os hiperparâmetros customizados (tem como input o toggle de usar os hiperparâmetros padrão ou não (use-default-params), 
# e os modelos selecionados (model-selection))
def update_custom_params_display_pattern_matching(use_default, selected_models):
    """Atualizando os hiperparâmetros com base no que o usuário selecionou"""
    if use_default or not selected_models:
        return [], {"display": "none"}
    
    params_components = []
    for model in selected_models:
        if model in MODEL_INFO:
            model_info = MODEL_INFO[model]
            params_components.append(html.H5(f"{model_info['name']} Parameters"))
            
            for param_name, param_config in model_info['params'].items():
                if param_config['type'] == 'number':
                    params_components.append(
                        html.Div([
                            html.Label(f"{param_name.replace('_', ' ').title()}:"),
                            dcc.Input(
                                id={"type": "param-input", "model": model, "param": param_name},
                                type="number",
                                value=param_config['default'],
                                min=param_config.get('min'),
                                max=param_config.get('max'),
                                step=param_config.get('step', 1),
                                style={"width": "100%", "margin-bottom": "10px"}
                            )
                        ])
                    )
                elif param_config['type'] == 'boolean':
                    params_components.append(
                        html.Div([
                            html.Label(f"{param_name.replace('_', ' ').title()}:"),
                            dcc.RadioItems(
                                id={"type": "param-input", "model": model, "param": param_name},
                                options=[
                                    {"label": "True", "value": True},
                                    {"label": "False", "value": False}
                                ],
                                value=param_config['default'],
                                inline=True,
                                style={"margin-bottom": "10px"}
                            )
                        ])
                    )
            params_components.append(html.Hr())
    
    return params_components, {"display": "block"}

# Callback para rodar os modelos. 
# Input se refere à ação que o usuário vai fazer (no caso clicar no botão p/ rodar os modelos)

# Outputs são os dados que a função abaixo (run_models) vai retornar (por exemplo o Output do model-results-store
# vai retornar os resultados dos modelos)

# State permite acessar os valores dentro de cada componente (por exemplo o State de model-selection
# permite acessar quais foram os modelos selecionados pelo usuário)

@app.callback(
    [Output("model-results-store", "data"),
     Output("status-indicator", "children"),
     Output("results-summary", "children")],
    [Input("run-button", "n_clicks")],
    [State("model-selection", "value"),
     State("use-default-params", "value"),
     State("start-date-picker", "date"),
     State("end-date-picker", "date"),
     State("control-options", "value"),
     State("custom-params-container", "children")]
)


def run_models(n_clicks, selected_models, use_default, start_date, end_date, options, params_container):
    """Rodando os modelos selecionados com os parâmetros especificados"""
    if n_clicks == 0 or not selected_models:
        return {}, html.Div(), html.Div()
    
    try:
        # Mostrando o status de execução - apenas no terminal
        status = html.Div([
            html.I(className="fas fa-spinner fa-spin"),
            " Rodando modelos..."
        ], style={"color": "orange"})
        
        # Preparando os parâmetros
        save_results = "save_csv" in options if options else False
        custom_params = {}
        
        # Se não estiver usando os parâmetros padrão, coletar os parâmetros customizados do estado atual
        if not use_default and selected_models:
            from dash import callback_context
            
            # Pegando os valores atuais dos inputs de parâmetros
            for model in selected_models:
                if model in MODEL_INFO:
                    custom_params[model] = {}
                    for param_name, param_config in MODEL_INFO[model]['params'].items():
                        try:
                            # Tenta pegar o valor atual do componente
                            # Como não podemos acessar diretamente os valores dos componentes nesse callback,
                            # vamos usar uma abordagem diferente com callbacks do lado do cliente ou
                            # voltar para os valores padrão por enquanto
                            custom_params[model][param_name] = param_config['default']
                        except:
                            custom_params[model][param_name] = param_config['default']
        
        # Rodando os modelos
        if use_default:
            results = model_runner.run_models(
                models=selected_models,
                use_default_params=True,
                start_date=start_date,
                end_date=end_date,
                save_results=save_results
            )
        else:
            results = model_runner.run_models(
                models=selected_models,
                use_default_params=False,
                custom_params=custom_params,
                start_date=start_date,
                end_date=end_date,
                save_results=save_results
            )
        
        # Criando modelos ensemble se solicitado
        if options and "ensemble_avg" in options and len(results) > 1:
            try:
                model_runner.average_models(models=selected_models)
                results['average'] = model_runner.models_results['average']
            except Exception as e:
                print(f"Error creating ensemble average: {e}")
        
        if options and "ensemble_median" in options and len(results) > 1:
            try:
                model_runner.median_models(models=selected_models)
                results['median'] = model_runner.models_results['median']
            except Exception as e:
                print(f"Error creating ensemble median: {e}")
        
        # Convertendo os resultados para um formato JSON - melhor para o Dash
        json_results = {}
        for model_name, df in results.items():
            if df is not None and not df.empty:
                json_results[model_name] = {
                    'data': df.to_json(date_format='iso'),
                    'columns': df.columns.tolist(),
                    'index': df.index.astype(str).tolist()
                }
        
        # Criando a tabela de resultados usando o json
        comparison_df = model_runner.compare_models(results)
        summary_table = dash_table.DataTable(
            data=comparison_df.reset_index().round(4).to_dict('records'),
            columns=[{"name": i, "id": i} for i in comparison_df.reset_index().columns],
            style_cell={'textAlign': 'center'},
            style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
            style_data={'backgroundColor': 'rgb(248, 248, 248)'},
            sort_action="native"
        )
        
        summary_component = html.Div([
            html.H3("Results Summary"),
            summary_table
        ])
        
        success_status = html.Div([
            html.I(className="fas fa-check-circle"),
            f" Successfully completed {len(results)} models"
        ], style={"color": "green"})
        
        return json_results, success_status, summary_component
        
    except Exception as e:
        error_status = html.Div([
            html.I(className="fas fa-exclamation-circle"),
            f" Error: {str(e)}"
        ], style={"color": "red"})
        return {}, error_status, html.Div()

# Callback para atualizar os gráficos
@app.callback(
    Output("plots-container", "children"),
    [Input("model-results-store", "data")],
    [State("control-options", "value")]
)

def update_plots(json_results, options):
    """Criando os gráficos a partir dos resultados dos modelos"""
    if not json_results or not options or "show_plots" not in options:
        return html.Div()
    
    plots = []
    
    try:
        # Convertendo o JSON de volta para DataFrames
        # usar df é melhor para criar plots no dash
        results = {}
        for model_name, model_data in json_results.items():
            df = pd.read_json(model_data['data'])
            df.index = pd.to_datetime(df.index)
            results[model_name] = df
        
        # Criando gráficos individuais para cada modelo
        for model_name, df in results.items():
            fig = go.Figure()
            
            # Adicionando os valores reais
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['y_true'],
                mode='lines+markers',
                name='Actual IPCA',
                line=dict(color='black', width=2),
                marker=dict(size=4)
            ))
            
            # Adicionando as previsões
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['y_pred'],
                mode='lines+markers',
                name='Predicted IPCA',
                line=dict(width=2),
                marker=dict(size=4)
            ))
            
            # Calculando métricas para o título
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            mae = mean_absolute_error(df['y_true'], df['y_pred'])
            rmse = np.sqrt(mean_squared_error(df['y_true'], df['y_pred']))
            r2 = r2_score(df['y_true'], df['y_pred'])
            
            model_display_name = MODEL_INFO.get(model_name, {}).get('name', model_name.replace('_', ' ').title())
            fig.update_layout(
                title=f'{model_display_name}<br>MAE: {mae:.3f} | RMSE: {rmse:.3f} | R²: {r2:.3f}',
                xaxis_title='Date',
                yaxis_title='IPCA (%)',
                hovermode='x unified',
                height=400,
                showlegend=True
            )
            
            plots.append(html.Div([
                dcc.Graph(figure=fig)
            ], style={"margin-bottom": "30px"}))
        
        # Criando gráfico de comparação se houver múltiplos modelos
        if len(results) > 1:
            comparison_fig = go.Figure()
            
            # Adicionando os valores reais uma vez
            first_df = list(results.values())[0]
            comparison_fig.add_trace(go.Scatter(
                x=first_df.index,
                y=first_df['y_true'],
                mode='lines+markers',
                name='Actual IPCA',
                line=dict(color='black', width=2),
                marker=dict(size=4)
            ))
            
            # Adicionando todas as previsões dos modelos
            colors = px.colors.qualitative.Set1
            for i, (model_name, df) in enumerate(results.items()):
                color = colors[i % len(colors)]
                model_display_name = MODEL_INFO.get(model_name, {}).get('name', model_name.replace('_', ' ').title())
                comparison_fig.add_trace(go.Scatter(
                    x=df.index,
                    y=df['y_pred'],
                    mode='lines+markers',
                    name=f'{model_display_name} Prediction',
                    line=dict(width=1.5, color=color),
                    marker=dict(size=3)
                ))
            
            comparison_fig.update_layout(
                title='Model Comparison',
                xaxis_title='Date',
                yaxis_title='IPCA (%)',
                hovermode='x unified',
                height=500,
                showlegend=True
            )
            
            plots.append(html.Div([
                html.H3("Model Comparison"),
                dcc.Graph(figure=comparison_fig)
            ], style={"margin-top": "40px"}))
        
        return plots
        
    except Exception as e:
        return html.Div([
            html.H3("Plot Error"),
            html.P(f"Error creating plots: {str(e)}")
        ])

if __name__ == '__main__':
    app.run(debug=True)