"""
Arquivo python final de todos os modelos de previsão a curto prazo do IPCA Total.

Os modelos utilizados aqui são: 
- Lasso
- Adaptive Lasso
- Elastic Net
- Adaptive Elastic Net

Todos os modelos foram criados, testados e otimizados em diferentes arquivos jupyter notebook, que são mais didáticos do que um arquivo python normal.
A ideia de consolidar tudo isso (mesmo que tenha levado bastante tempo) é para poder ter um arquivo integrado, que rode tudo para o usuário, e que 
sirva como base para a criação de um dashboard de previsão (ipca_dashboard.py).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import requests
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

# Sklearn imports
from sklearn.linear_model import Lasso, ElasticNet, ElasticNetCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit

# Additional imports for Adaptive Lasso
from asgl import Regressor
from sklearn.model_selection import GridSearchCV

# BCB data imports
from bcb import sgs

import warnings
# Suppress specific numpy runtime warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

#from otimizar_transformacao_ipcatotal import get_df_por_lag


class IPCATotalModelRunner:
    """
    Classe que vai rodar todos os modelos de previsão. 
    Vai servir como base para a criação de um dashboard de previsão.
    
    Esta classe contém todos os quatro modelos (Lasso, Adaptive Lasso, Elastic Net, Adaptive Elastic Net) com seus hiperparâmetros otimizados.
    Esses foram os modelos que renderam os melhores resultados nos testes de backtest.
    Além desses, também testei Random Forest, Random Forest + Lasso, LSTM, Ridge e CSR.
    Mas como esses mdoelos não renderem resultados remotamente satisfatórios, não os incluí aqui. 
    OBS: Os códigos desses modelos ainda estão em jupyter notebook e não foram apagados
    """
    
    def __init__(self):
        """
        Inicializando a classe com os dados necessários
        """

        # Dicionário que vai armazenar os resultados de todos os modelos
        self.models_results = {}

        # Dicionário que contem as transformações que o Victor enviou, vai ser usado para encontrar as melhores transformações para cada variável
        self.dict_transformacoes = {
            'original': lambda x: x,
            'diff': lambda x: x.diff(),
            'diff_2': lambda x: x.diff().diff(),
            'log': lambda x: np.log(x.clip(lower=0.001)),  # evita log de negativo
            'diff_log': lambda x: np.log1p(x.clip(lower=0)).diff(),
            'diff_2_log': lambda x: np.log1p(x.clip(lower=0)).diff().diff(),
            'diff_3_log': lambda x: np.log1p(x.clip(lower=0)).diff().diff().diff(),
            'pct_change_diff': lambda x: (x.pct_change(fill_method=None)).diff(),
        }
        
        # Melhores hiperparâmetros encontrados para cada modelo. Todos foram testados usando a função hyperparameter_grid_search
        # Usuário vai poder trocar os hiperparâmetros como quiser, mas os valores default são esses
        self.best_params = {
            'lasso': {
                'window_size': 90,
                'val_size': 48,
                'alphas': np.logspace(-4, 4, 50)
            },
            'adaptive_lasso': {
                'window_size': 36,
                'val_size': 12,
                'n_splits': 2,
                'gap': 1,
                'retune_every': 3,
                'lambda1_weights': (1e-4, 1e-3, 1e-2, 1e-1),
                'alphas': np.logspace(np.log10(7.86e-4), np.log10(1.2694e-2), 25)
            },
            'elastic_net': {
                'window_size': 48,
                'val_size': 12,
                'val_splits': 2,
                'gap': 2,
                'retune_every': 6,
                'l1_ratios': (0.1, 0.3, 0.5, 0.7, 0.9)
            },
            'adaptive_elastic_net': {
                'window_size': 60,
                'val_size': 24,
                'val_splits': 2,
                'gap': 1,
                'retune_every': 3,
                'l1_ratios': (0.1, 0.3, 0.5, 0.7, 0.9),
                'gamma': 1.0,
                'eps': 1e-6
            }
        }

    def optimize_and_transform_features(self, df_sample, target_sample, df_full):
        """
        Método que vai calcular as melhores transformações para cada variável. Vai usar o sample_size inicial
        de cada modelo para encontrar as melhores transformações. Assim que elas foram encontradas, vai aplicar
        essas transformações para o dataset completo. É como se fôssemos usar apenas a primeira janela de treino
        para SABER as melhores transformações, que podemos assumir que sempre vamos ter disponível, e depois aplicar
        essas transformações para o dataset completo. 

        Anteriormente eu estava calculando usando o dataset completo (o que produziu resultados ainda melhores), mas isso
        não é possível, já que gera data leakage / look-forward bias, pois utiliza dados que em teoria não estariam disponíveis. 
        
        
        Args:
            df_sample: DataFrame apenas com o sample_size de cada modelo, que vai ser usado para encontrar as melhores transformações.
            target_sample: Series com o target para o sample_size de cada modelo, que vai ser usado para encontrar as melhores transformações.
            df_full: DataFrame completo, sem target e sem transformações - onde as transformações serão aplicadas.
            
        Retorna:
            DataFrame com as melhores transformações aplicadas ao dataset completo.
        """

        print("Encontrando as melhores transformações baseadas nas correlações com o target...\n")
        
        # Lista para armazenar todos os resultados de cada variável
        todos_resultados = []

        # Loop sobre cada coluna dentro da df_sample (não contem a target)
        for coluna in df_sample.columns:
            best_corr_abs = 0
            best_transformation = 'original'
            best_corr = 0
            
            # Loop interno de transformações
            for nome_transformacao, funcao_transformacao in self.dict_transformacoes.items():
                try:
                    # Aplicando a função de transformação na amostra
                    serie_transformada = funcao_transformacao(df_sample[coluna])

                    # Alinhando os índices e removendo valores NaN
                    common_index = serie_transformada.index.intersection(target_sample.index)
                    serie_clean = serie_transformada.loc[common_index].dropna()
                    target_clean = target_sample.loc[serie_clean.index]

                    # Definindo um mínimo para podermos calcular - apenas uma garantia extra
                    if len(serie_clean) > 10:  
                        correlacao = serie_clean.corr(target_clean)
                        correlacao_abs = abs(correlacao) if not pd.isna(correlacao) else 0
                        
                        # Atualizar se esta é a melhor transformação até agora
                        if correlacao_abs > best_corr_abs:
                            best_corr_abs = correlacao_abs
                            best_transformation = nome_transformacao
                            best_corr = correlacao
                        
                except Exception as e:
                    print(f"Erro ao processar {coluna} com transformação {nome_transformacao}: {e}")
                    continue
            
            # Armazenar apenas a melhor transformação para esta variável
            todos_resultados.append({
                'variavel': coluna,
                'transformacao': best_transformation,
                'correlacao': best_corr,
                'correlacao_abs': best_corr_abs
            })
        
        # Criar DataFrame com melhores transformações
        melhores_transformacoes = pd.DataFrame(todos_resultados)
        
        print(f"Melhores transformações encontradas para {len(melhores_transformacoes)} variáveis")
        #print("\nTop 10 transformations by correlation:")
        #print(melhores_transformacoes.nlargest(10, 'correlacao_abs')[['variavel', 'transformacao', 'correlacao']])
        
        # Aplicar as melhores transformações ao dataset completo
        print("Aplicando as melhores transformações ao dataset completo...\n")
        df_transformado = pd.DataFrame(index=df_full.index)
        
        # Loop sobre cada variável e transformação
        for _, row in melhores_transformacoes.iterrows():
            variavel = row['variavel']
            transformacao = row['transformacao']

            try:
                if variavel in df_full.columns and transformacao in self.dict_transformacoes:
                    serie_original = df_full[variavel]
                    serie_transformada = self.dict_transformacoes[transformacao](serie_original)
                    nome_coluna = f"{variavel}_{transformacao}"
                    df_transformado[nome_coluna] = serie_transformada
                else:
                    print(f"[AVISO] Variável '{variavel}' ou transformação '{transformacao}' não encontrada.")

            except Exception as e:
                print(f"[ERRO] Erro ao processar {variavel} com {transformacao}: {e}")
        
        return df_transformado, melhores_transformacoes
    
    def load_data(self, sample_size):
        """
        Método para puxar os dados. Aqui estou usando uma df salva localmente. Isso porque se for usar a API, demora mais tempo para rodar.
        Esse método vai ser usado para o backtest de cada modelo. Vai utilizar o método optimize_and_transform_features para transformar
        as features.

        IMPORTANTE: Aqui estamos usando uma df salva localmente, pois se for usar a API, demora mais tempo para rodar.
        
        Args:
            sample_size: Número de observações para usar para selecionar as melhores transformações, apenas.

        Retorna:
            X: DataFrame com as features (já transformadas, usando o método optimize_and_transform_features)
            y: Series com a target (IPCA)
        """
        print(f"Puxando dados de df_defasada_sem_transformacoes.csv...")
        print(f"Usando as primeiras {sample_size} observações para selecionar as melhores transformações...")

        """
        #IMPORTANTE: Caso queira usar a API do BCB e IBGE, use as seguintes linhas de código.
        #Mas lembre-se que isso vai demorar mais tempo para rodar.

        #Fazendo uma df com todas as dfs defasadas
        df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series = get_df_por_lag()    

        # Converter target_series para DataFrame se necessário
        if isinstance(target_series, pd.Series):
            target_df = target_series.reset_index()
            target_df.columns = ['Date', 'ipca_total']
        else:
            target_df = target_series

        # Fazer merges sequenciais
        df_sem_transformacoes = df_lag0_final.copy()
        df_sem_transformacoes = pd.merge(df_sem_transformacoes, df_lag1_final, on='Date', how='inner')
        df_sem_transformacoes = pd.merge(df_sem_transformacoes, df_lag2_final, on='Date', how='inner')
        df_sem_transformacoes = pd.merge(df_sem_transformacoes, df_lag3_final, on='Date', how='inner')
        df_sem_transformacoes = pd.merge(df_sem_transformacoes, target_df, on='Date', how='inner')

        df_defasada = df_sem_transformacoes.copy()

        """

        # Carregando os dados (já defasados) sem transformações (salvos localmente)
        df_defasada = pd.read_csv('df_defasada_sem_transformacoes.csv', index_col='Date', parse_dates=True)
        df_defasada = df_defasada.dropna()
        
        # Carregando a target (IPCA series 433) - puxando direto da API do BCB
        y_full = sgs.get(433, start='2005-01-01')
        y_full.columns = ['ipca']
        y_full = y_full.dropna()
        
        # Alinhando os índices entre as features e a target
        common_index = df_defasada.index.intersection(y_full.index)
        df_defasada = df_defasada.loc[common_index]
        y_full = y_full.loc[common_index]
        
        # Separando a target se ela existir no dataframe
        if 'ipca_total' in df_defasada.columns:
            target_in_df = df_defasada['ipca_total']
            df_features = df_defasada.drop(columns=['ipca_total'])
            
            # Se a target existir no dataframe, usa ela, caso contrário, usa a target do BCB
            if not target_in_df.isna().all():
                y_full = target_in_df.to_frame()
                y_full.columns = ['ipca']
        else:
            df_features = df_defasada.copy()
         
        # Garantindo que temos dados suficientes para o sample_size
        if len(df_features) < sample_size:
            raise ValueError(f"Sem dados suficientes. Dados disponíveis: {len(df_features)}, Dados necessários: {sample_size}")
        
        print(f"Total de observações disponíveis: {len(df_features)}")
        print(f"Total de variáveis disponíveis: {df_features.shape[1]}")
        
        # Criando o sample para selecionar as melhores transformações (primeiras observações)
        # Esse df vai servir como input para o método optimize_and_transform_features
        df_sample = df_features.iloc[:sample_size].copy()
        target_sample = y_full.iloc[:sample_size]['ipca'].copy()
        
        print(f"\nCalculando as melhores transformações baseadas no sample de {len(df_sample)} observações...")
        
        # Calculando as melhores transformações baseadas no sample
        df_transformado, melhores_transformacoes = self.optimize_and_transform_features(
            df_sample, target_sample, df_features
        )
        
        # Removendo linhas com valores NaN após a transformação
        df_transformado = df_transformado.replace([np.inf, -np.inf], np.nan)
        df_transformado = df_transformado.dropna()
        
        # Alinhando a target com as features transformadas
        common_final_index = df_transformado.index.intersection(y_full.index)
        X = df_transformado.loc[common_final_index]
        y = y_full.loc[common_final_index]
        
        # Selecionando apenas as colunas numéricas - garantia extra
        X = X.select_dtypes(include=[np.number])
        
        print(f"Dataset final shape:")
        print(f"Nº de Features: {X.shape[1]} variáveis")
        print(f"Nº de Observações: {X.shape[0]}")
        print(f"Nº de Observações da Target: {y.shape[0]}")
        print(f"Data range: {X.index.min()} to {X.index.max()}")
        

        """
        Caso queira salvar o dataset transformado, descomente a parte abaixo.

        # Salvando o dataset transformado para referência
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"df_final_transformado_sample{sample_size}_{timestamp}.csv"

        # Combine features and target for saving
        df_output = X.copy()
        df_output['ipca_target'] = y['ipca']
        df_output.to_csv(output_filename)
        print(f"Transformed dataset saved to: {output_filename}")
        """

        # Store transformation info
        transformation_info = {
            'sample_size_used': sample_size,
            'total_observations': len(df_transformado),
            'transformations_applied': len(melhores_transformacoes),
            'best_transformations': melhores_transformacoes
        }

        return X, y
    
    def lasso_backtest(self, 
                      window_size: int = None, 
                      alphas: np.ndarray = None, 
                      val_size: int = None,
                      scale: bool = True) -> pd.DataFrame:
        """
        Regressão Lasso com hiperparâmetros otimizados.
        
        Args:
            window_size: Tamanho da janela de treino
            alphas: Valores de alpha para testar
            val_size: Tamanho da janela de validação
            scale: Se devemos standardizar as features
            
        Returns:
            DataFrame com os resultados do backtest
        """
        
        # Usando os melhores hiperparâmetros (default) se não forem fornecidos
        params = self.best_params['lasso']
        window_size = window_size or params['window_size']
        alphas = alphas if alphas is not None else params['alphas']
        val_size = val_size or params['val_size']

        # Carregando os dados
        X, y = self.load_data(sample_size=window_size)
        
        # Iniciando o tempo de execução
        start_time = time.time()

        # Garantindo que X e y têm o mesmo índice e que val_size é menor que window_size
        assert (X.index == y.index).all(), "X e y precisam ter o mesmo índice"
        assert val_size < window_size, "val_size deve ser menor que window_size"
        assert len(X) > window_size, "Dados insuficientes para a janela escolhida"

        # Listas que vão armazenar resultados de cada janela
        previsoes, valores_reais, datas, melhores_alphas, melhores_mse = [], [], [], [], []

        # Loop sobre cada janela
        for start in range(window_size, len(X)):
            X_train = X.iloc[start-window_size:start]
            y_train = y.iloc[start-window_size:start]
            X_test = X.iloc[start:start+1]
            y_test = y.iloc[start:start+1]
            
            # Separando a janela de treino e validação
            X_interno, y_interno = X_train.iloc[:-val_size], y_train.iloc[:-val_size]
            X_val, y_val = X_train.iloc[-val_size:], y_train.iloc[-val_size:]
            
            # Standardizando as features se necessário
            if scale:
                scaler_train = StandardScaler().fit(X_train)
                scaler_interno = StandardScaler().fit(X_interno)
            
                X_interno = scaler_interno.transform(X_interno)
                X_val = scaler_interno.transform(X_val)
        
                X_train = scaler_train.transform(X_train)
                X_test = scaler_train.transform(X_test)

            best_mse, best_alpha = np.inf, None
            
            # Selecionando o melhor alpha com base no MSE de validação
            for alpha in alphas:
                model_interno = Lasso(alpha=alpha, max_iter=50000)
                model_interno.fit(X_interno, y_interno)
                y_hat_val = model_interno.predict(X_val)
                
                mse = mean_squared_error(y_val, y_hat_val)
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = alpha
            
            melhores_alphas.append(best_alpha)
            melhores_mse.append(best_mse)

            # Treinando o modelo final com o melhor alpha
            modelo_final = Lasso(alpha=best_alpha, max_iter=50000).fit(X_train, y_train)
            final_pred = modelo_final.predict(X_test)[0]

            # Armazenando os resultados
            previsoes.append(final_pred)
            valores_reais.append(y_test.values[0])
            datas.append(y_test.index[0])

        # Criando o DataFrame com os resultados
        results_df = pd.DataFrame({
            'Date': datas,
            'y_true': valores_reais,
            'y_pred': previsoes,
            'alpha': melhores_alphas,
            'MSE': melhores_mse
        }).set_index('Date')

        # Calculando as métricas, comparando com os valores reais
        results_df['y_true'] = results_df['y_true'].astype(float)

        mse = mean_squared_error(results_df['y_true'], results_df['y_pred'])
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(results_df['y_true'], results_df['y_pred'])
        r2 = r2_score(results_df['y_true'], results_df['y_pred'])

        # Imprimindo as métricas
        print(f"\nLasso - MSE={mse:.6f} | RMSE={rmse:.6f} | MAE={mae:.6f} | R²={r2:.6f}")
        print(f"Lasso - Tempo: {time.time() - start_time:.2f} segundos\n")

        return results_df
    
    def adaptive_lasso_backtest(self,
                               window_size: int = None,
                               alphas: np.ndarray = None,
                               val_size: int = None,
                               lambda1_weights: tuple = None,
                               n_splits: int = None,
                               gap: int = None,
                               retune_every: int = None,
                               scale: bool = True) -> pd.DataFrame:
        """
        Regressão Lasso adaptativa com hiperparâmetros otimizados.
        
        Args:
            window_size: Tamanho da janela de treino
            alphas: Valores de alpha para testar
            val_size: Tamanho da janela de validação
            lambda1_weights: Pesos de lambda1 para a penalidade do adlasso
            n_splits: Número de splits para a validação cruzada temporal
            gap: Gap para a validação cruzada temporal
            retune_every: Retreinamento dos hiperparâmetros a cada K janelas
            scale: Se devemos standardizar as features
            
        Returns:
            DataFrame com os resultados do backtest
        """

        # Usando os melhores hiperparâmetros (default) se não forem fornecidos
        params = self.best_params['adaptive_lasso']
        window_size = window_size or params['window_size']
        alphas = alphas if alphas is not None else params['alphas']
        val_size = val_size or params['val_size']
        lambda1_weights = lambda1_weights or params['lambda1_weights']
        n_splits = n_splits or params['n_splits']
        gap = gap or params['gap']
        retune_every = retune_every or params['retune_every']
        
        # Carregando os dados
        X, y = self.load_data(sample_size=window_size)

        # Iniciando o tempo de execução
        start_time = time.time()

        # Garantindo que X e y têm o mesmo índice e que val_size é menor que window_size
        assert (X.index == y.index).all(), "X e y precisam ter o mesmo índice"
        assert val_size < window_size, "val_size deve ser menor que window_size"
        assert len(X) > window_size, "Dados insuficientes para a janela escolhida"

        splits_efetivos = min(n_splits, max(2, (window_size - gap) // max(val_size, 1) - 1))
        if splits_efetivos < 2:
            splits_efetivos = 2

        """
        Explicação do TimeSeriesSplit:
        Aqui estou usando TimeSeriesSplit e GridSearchCV para encontrar o melhor alpha (usando o scoring de MSE). 
        O TimeSeriesSplit é responsável por separar a variável x e y em 'dobras de validação cruzada' (separando em blocos), 
        de tal maneira que preserva a ordem temporal (ou seja, essa separação não é feita de maneira aleatória). 
        """
        tscv = TimeSeriesSplit(n_splits=splits_efetivos, test_size=val_size, gap=gap)

        # Criando o modelo de regressão Lasso adaptativa
        alasso = Regressor(
            model='lm',
            penalization='alasso',
            solver='CLARABEL',
            weight_technique='lasso'
        )

        """
        Explicação do Pipeline:

        """

        # Criando o pipeline com o scaler e o modelo
        scaler_step = StandardScaler() if scale else 'passthrough'
        pipe = Pipeline([('scaler', scaler_step), ('alasso', alasso)])

        # Criando o grid de hiperparâmetros para o GridSearchCV
        param_grid = {
            'alasso__lambda1': list(alphas),
            'alasso__lambda1_weights': list(lambda1_weights)
        }
        """
        Explicação do GridSearchCV:
        Esses blocos (criados pelo TimeSeriesSplit) vão ser usados na função GridSearchCV, que usa cross-validation para encontrar os melhores 
        hiperparâmetros (lambda1 e lambda1_weights) para o meu modelo, com base no scoring definido (aqui eu usei o MSE). 
        O TimeSeriesSplit separa o conjunto em dobras temporais, enquanto o GridSearchCV encontra os melhores hiperparâmetros 
        (usando as dobras encontradas no TimeSeriesSplit) com base no scoring que eu defini.
        """
        def make_search():
            return GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                scoring='neg_mean_squared_error',
                cv=tscv,
                n_jobs=-1,
                refit=True,
                verbose=0
            )

        # Listas que vão armazenar os resultados (best_params_cache vai armazenar os melhores hiperparâmetros definidos pelo GridSearchCV)
        best_params_cache = {"lambda1": None, "lambda1_weights": None}
        previsoes, valores_reais, datas = [], [], []
        melhores_alphas, melhores_pesos = [], []

        # Loop sobre cada janela
        for start in range(window_size, len(X)):
            X_train = X.iloc[start-window_size:start]
            y_train = y.iloc[start-window_size:start]
            X_test = X.iloc[start:start+1]
            y_test = y.iloc[start:start+1]

            # Verificando se devemos retreinar os hiperparâmetros (com base no que foi definido no params)
            need_retune = (start % retune_every == 0) or (best_params_cache["lambda1"] is None)

            # Se devemos retreinar os hiperparâmetros, fazemos isso
            if need_retune:
                search = make_search()
                search.fit(X_train, y_train.values.ravel())
                best_l1 = search.best_params_['alasso__lambda1']
                best_w = search.best_params_['alasso__lambda1_weights']
                best_pipe = search.best_estimator_
                best_params_cache["lambda1"] = best_l1
                best_params_cache["lambda1_weights"] = best_w
            else:
                tuned_pipe = Pipeline([
                    ('scaler', scaler_step),
                    ('alasso', Regressor(
                        model='lm',
                        penalization='alasso',
                        solver='CLARABEL',
                        weight_technique='lasso',
                        lambda1=best_params_cache["lambda1"],
                        lambda1_weights=best_params_cache["lambda1_weights"]
                    ))
                ])
                best_pipe = tuned_pipe.fit(X_train, y_train.values.ravel())
                best_l1 = best_params_cache["lambda1"]
                best_w = best_params_cache["lambda1_weights"]

            # Usando o melhor pipeline para fazer a previsão
            y_pred = float(best_pipe.predict(X_test)[0])
            y_true_scalar = y_test.iloc[0].item()

            previsoes.append(y_pred)
            valores_reais.append(y_true_scalar)
            datas.append(y_test.index[0])
            melhores_alphas.append(best_l1)
            melhores_pesos.append(best_w)

        # Criando o DataFrame com os resultados
        results_df = pd.DataFrame({
            'y_true': valores_reais,
            'y_pred': previsoes,
            'alpha': melhores_alphas,
            'alpha_weights': melhores_pesos
        }, index=pd.Index(datas, name='Date'))

        # Calculando as métricas, comparando com os valores reais
        results_df['y_true'] = results_df['y_true'].astype(float)

        mse = mean_squared_error(results_df['y_true'], results_df['y_pred'])
        rmse = mse ** 0.5
        mae = mean_absolute_error(results_df['y_true'], results_df['y_pred'])
        r2 = r2_score(results_df['y_true'], results_df['y_pred'])

        # Imprimindo as métricas
        print(f"\nAdaptive Lasso - MSE={mse:.6f} | RMSE={rmse:.6f} | MAE={mae:.6f} | R²={r2:.6f}")
        print(f"Adaptive Lasso - Tempo: {time.time() - start_time:.2f} segundos\n")

        return results_df
    
    def elastic_net_backtest(self,
                            window_size: int = None,
                            val_splits: int = None,
                            val_size: int = None,
                            retune_every: int = None,
                            l1_ratios: tuple = None,
                            gap: int = None,
                            alphas: np.ndarray = None,
                            scale: bool = True,
                            max_iter: int = 50000,
                            tol: float = 1e-4,
                            random_state: int = 42) -> pd.DataFrame:
        """
        Regressão Elastic Net com hiperparâmetros otimizados.
        
        Args:
            window_size: Tamanho da janela de treino
            val_splits: Número de splits para a validação cruzada temporal
            val_size: Tamanho da janela de validação
            retune_every: Retreinamento dos hiperparâmetros a cada K janelas
            l1_ratios: Valores de l1_ratio para testar
            gap: Gap para a validação cruzada temporal
            alphas: Valores de alpha para testar
            scale: Se devemos standardizar as features
            max_iter: Número máximo de iterações para o solver
            tol: Tolerância para o solver
            random_state: Random state para reproducibilidade
            
        Returns:
            DataFrame com os resultados do backtest
        """

        # Usando os melhores hiperparâmetros (default) se não forem fornecidos
        params = self.best_params['elastic_net']
        window_size = window_size or params['window_size']
        val_splits = val_splits or params['val_splits']
        val_size = val_size or params['val_size']
        retune_every = retune_every or params['retune_every']
        l1_ratios = l1_ratios or params['l1_ratios']
        gap = gap or params['gap']

        # Carregando os dados
        X, y = self.load_data(sample_size=window_size)
        
        # Iniciando o tempo de execução
        start_time = time.time()

        # Garantindo que X e y têm o mesmo índice e que val_size é menor que window_size
        assert (X.index == y.index).all(), "X e y precisam ter o mesmo índice"
        assert val_size < window_size, "val_size deve ser menor que window_size"
        assert len(X) > window_size, "Dados insuficientes para a janela escolhida"
        
        # Convertendo X e y para numpy
        X_val = X.to_numpy(copy=False)
        y_val = y.to_numpy(copy=False).ravel()

        # Criando o TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=val_splits, test_size=val_size, gap=gap)
        
        # Função para fazer a previsão de cada janela
        def fit_predict_window(start, best_params_cache):
            X_train, y_train = X_val[start-window_size:start], y_val[start-window_size:start]  
            X_test, y_test = X_val[start:start+1], y_val[start]

            # Se devemos retreinar os hiperparâmetros, fazemos isso
            if (start % retune_every == 0) or (best_params_cache.get("alpha") is None):
                steps_cv = []
                if scale:
                    steps_cv.append(("scaler", StandardScaler()))
                
                # Criando o ElasticNetCV
                enetcv = ElasticNetCV(
                    l1_ratio=l1_ratios, alphas=alphas, cv=tscv,
                    max_iter=max_iter, tol=tol, random_state=random_state, n_jobs=1
                )
                steps_cv.append(("model", enetcv))

                # Criando o Pipeline
                pipe_cv = Pipeline(steps_cv)

                # Treinando o Pipeline
                pipe_cv.fit(X_train, y_train)

                # Armazenando os melhores hiperparâmetros
                best_alpha = pipe_cv.named_steps["model"].alpha_
                best_l1 = pipe_cv.named_steps["model"].l1_ratio_
                best_params_cache["alpha"] = float(best_alpha)
                best_params_cache["l1"] = float(best_l1)
            else:
                best_alpha = best_params_cache["alpha"]
                best_l1 = best_params_cache["l1"]

            # Criando o Pipeline
            steps = []
            if scale:
                steps.append(("scaler", StandardScaler()))
            steps.append(("model", ElasticNet(alpha=best_alpha, l1_ratio=best_l1,
                                            max_iter=max_iter, tol=tol,
                                            random_state=random_state)))
            model = Pipeline(steps)

            # Treinando o Pipeline com os dados finais
            model.fit(X_train, y_train)
            y_hat = model.predict(X_test)[0]

            return y_test, y_hat, best_alpha, best_l1, y.index[start]

        # Criando o cache para os melhores hiperparâmetros
        best_params_cache = {"alpha": None, "l1": None}

        # Loop sobre cada janela
        outs = [
            fit_predict_window(start, best_params_cache)
            for start in range(window_size, len(X_val))
        ]

        # Criando o DataFrame com os resultados
        y_true, y_pred, alphas_used, l1_used, dates = zip(*outs)
        results_df = pd.DataFrame({
            "y_true": y_true,
            "y_pred": y_pred,
            "alpha": alphas_used,
            "l1_ratio": l1_used
        }, index=pd.Index(dates, name="Date"))

        # Convertendo y_true para float
        results_df['y_true'] = results_df['y_true'].astype(float)

        # Calculando as métricas, comparando com os valores reais
        mse = mean_squared_error(results_df["y_true"], results_df["y_pred"])
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(results_df["y_true"], results_df["y_pred"])
        r2 = r2_score(results_df["y_true"], results_df["y_pred"])

        # Imprimindo as métricas
        print(f"\nElastic Net - MSE={mse:.6f} | RMSE={rmse:.6f} | MAE={mae:.6f} | R²={r2:.6f}")
        print(f"Elastic Net - Tempo: {time.time() - start_time:.2f} segundos\n")

        return results_df
    
    def adaptive_elastic_net_backtest(self,
                                     window_size: int = None,
                                     val_splits: int = None,
                                     val_size: int = None,
                                     retune_every: int = None,
                                     l1_ratios: tuple = None,
                                     alphas: np.ndarray = None,
                                     gap: int = None,
                                     scale: bool = True,
                                     max_iter: int = 50000,
                                     tol: float = 1e-4,
                                     gamma: float = None,
                                     eps: float = None,
                                     random_state: int = 42) -> pd.DataFrame:
        """
        Regressão Elastic Net adaptativa com hiperparâmetros otimizados.
        
        Args:
            window_size: Tamanho da janela de treino
            val_splits: Número de splits para a validação cruzada temporal
            val_size: Tamanho da janela de validação
            retune_every: Retreinamento dos hiperparâmetros a cada K janelas
            l1_ratios: Valores de l1_ratio para testar
            alphas: Valores de alpha para testar
            gap: Gap para a validação cruzada temporal
            scale: Se devemos standardizar as features
            max_iter: Número máximo de iterações para o solver
            tol: Tolerância para o solver
            gamma: Expoente para os pesos adaptativos
            eps: Constante de estabilidade para os pesos adaptativos
            random_state: Random state para reproducibilidade
            
        Returns:
            DataFrame com os resultados do backtest
        """

        # Usando os melhores hiperparâmetros (default) se não forem fornecidos
        params = self.best_params['adaptive_elastic_net']
        window_size = window_size or params['window_size']
        val_splits = val_splits or params['val_splits']
        val_size = val_size or params['val_size']
        retune_every = retune_every or params['retune_every']
        l1_ratios = l1_ratios or params['l1_ratios']
        gap = gap or params['gap']
        gamma = gamma or params['gamma']
        eps = eps or params['eps']
        
        start_time = time.time()

        # Carregando os dados
        X, y = self.load_data(sample_size=window_size)

        # Garantindo que X e y têm o mesmo índice e que val_size é menor que window_size
        assert (X.index == y.index).all(), "X e y precisam ter o mesmo índice"
        assert val_size < window_size, "val_size deve ser menor que window_size"
        assert len(X) > window_size, "Dados insuficientes para a janela escolhida"
        
        # Convertendo X e y para numpy
        X_val = X.to_numpy(copy=False)
        y_val = y.to_numpy(copy=False).ravel()

        # Criando o TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=val_splits, test_size=val_size, gap=gap)
        
        best_params_cache = {"alpha": None, "l1": None, "w": None}

        # Função para fazer a previsão de cada janela
        def fit_predict_window(start, cache):
            local_cache = cache.copy() if cache else {"alpha": None, "l1": None, "w": None}

            X_train_raw = X_val[start-window_size:start]
            y_train = y_val[start-window_size:start]
            X_test_raw = X_val[start:start+1]
            y_test = y_val[start]

            # Se devemos standardizar as features, fazemos isso
            if scale:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train_raw)
                X_test = scaler.transform(X_test_raw)
            else:
                X_train = X_train_raw
                X_test = X_test_raw

            # Se devemos retreinar os hiperparâmetros, fazemos isso
            if (start % retune_every == 0) or (cache.get("alpha") is None):
                # Stage 1: Initial ENet
                enetcv_1 = ElasticNetCV(
                    l1_ratio=l1_ratios, alphas=alphas, cv=tscv,
                    max_iter=max_iter, tol=tol, random_state=random_state, n_jobs=1
                )
                enetcv_1.fit(X_train, y_train)
                beta_hat = enetcv_1.coef_.copy()

                # Adaptive weights
                w = 1.0 / (np.abs(beta_hat) + eps)**gamma
                w = np.clip(w, 1e-3, 1e3)

                # Stage 2: ENet on reweighted X
                Xw_train = X_train / w
                enetcv_2 = ElasticNetCV(
                    l1_ratio=l1_ratios, alphas=alphas, cv=tscv,
                    max_iter=max_iter, tol=tol, random_state=random_state, n_jobs=1
                )
                enetcv_2.fit(Xw_train, y_train)

                cache["alpha"] = float(enetcv_2.alpha_)
                cache["l1"] = float(enetcv_2.l1_ratio_)
                cache["w"] = w
            else:
                w = cache["w"]

            # Final fit
            Xw_train = X_train / w
            Xw_test = X_test / w

            final_enet = ElasticNet(
                alpha=cache["alpha"], l1_ratio=cache["l1"],
                max_iter=max_iter, tol=tol, random_state=random_state
            )
            final_enet.fit(Xw_train, y_train)
            y_hat = final_enet.predict(Xw_test)[0]

            return y_test, y_hat, cache["alpha"], cache["l1"], y.index[start]

        # Loop sobre cada janela
        outs = [
            fit_predict_window(start, best_params_cache)
            for start in range(window_size, len(X_val))
        ]

        # Criando o DataFrame com os resultados
        y_true, y_pred, alphas_used, l1_used, dates = zip(*outs)
        results_df = pd.DataFrame({
            "y_true": y_true,
            "y_pred": y_pred,
            "alpha": alphas_used,
            "l1_ratio": l1_used
        }, index=pd.Index(dates, name="Date"))

        # Convertendo y_true para float
        results_df["y_true"] = results_df["y_true"].astype(float)

        # Calculando as métricas, comparando com os valores reais
        mse = mean_squared_error(results_df["y_true"], results_df["y_pred"])
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(results_df["y_true"], results_df["y_pred"])
        r2 = r2_score(results_df["y_true"], results_df["y_pred"])

        # Imprimindo as métricas
        print(f"\nAdaptive Elastic Net - MSE={mse:.6f} | RMSE={rmse:.6f} | MAE={mae:.6f} | R²={r2:.6f}")
        print(f"Adaptive Elastic Net - Tempo: {time.time() - start_time:.2f} segundos\n")

        return results_df
    
    def run_models(self, 
                   models: List[str] = None,
                   use_default_params: bool = True,
                   custom_params: Dict = None,
                   start_date: str = None,
                   end_date: str = None,
                   save_results: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Roda os modelos selecionados com os parâmetros especificados.
        
        Args:
            models: Lista de modelos para rodar ['lasso', 'adaptive_lasso', 'elastic_net', 'adaptive_elastic_net']
            use_default_params: Se devemos usar os parâmetros otimizados (default)
            custom_params: Parâmetros customizados para os modelos (se use_default_params=False)
            start_date: Data de início para o período de modelagem
            end_date: Data de fim para o período de modelagem
            save_results: Se devemos salvar os resultados em CSV
            
        Returns:
            Dicionário com os resultados dos modelos
        """
        start_time = time.time()
        if models is None:
            models = ['lasso', 'adaptive_lasso', 'elastic_net', 'adaptive_elastic_net']
        
        """        # Filter data by date range if specified
        if start_date or end_date:
            date_mask = pd.Series(True, index=X.index)
            if start_date:
                date_mask &= (X.index >= start_date)
            if end_date:
                date_mask &= (X.index <= end_date)
            
            X = X.loc[date_mask]
            y = y.loc[date_mask]"""
        
        results = {}
        
        print(f"\n{'*'*50}")
        print(f"Rodando modelos: {models}")
        print(f"Usando parâmetros default: {use_default_params}")
        print(f"{'*'*50}")
        
        for model_name in models:
            print(f"\n{'='*50}")
            print(f"Rodando {model_name.upper()}")
            print(f"{'='*50}\n")
            
            try:
                if model_name == 'lasso':
                    if use_default_params:
                        results[model_name] = self.lasso_backtest()
                    else:
                        params = custom_params.get(model_name, {}) if custom_params else {}
                        results[model_name] = self.lasso_backtest(**params)
                
                elif model_name == 'adaptive_lasso':
                    if use_default_params:
                        results[model_name] = self.adaptive_lasso_backtest()
                    else:
                        params = custom_params.get(model_name, {}) if custom_params else {}
                        results[model_name] = self.adaptive_lasso_backtest(**params)
                
                elif model_name == 'elastic_net':
                    if use_default_params:
                        results[model_name] = self.elastic_net_backtest()
                    else:
                        params = custom_params.get(model_name, {}) if custom_params else {}
                        results[model_name] = self.elastic_net_backtest(**params)
                
                elif model_name == 'adaptive_elastic_net':
                    if use_default_params:
                        results[model_name] = self.adaptive_elastic_net_backtest()
                    else:
                        params = custom_params.get(model_name, {}) if custom_params else {}
                        results[model_name] = self.adaptive_elastic_net_backtest(**params)
                
                # Salvar resultados se solicitado no método
                if save_results:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"results_{model_name}_consolidated_{timestamp}.csv"
                    results[model_name].to_csv(filename)
                    print(f"Results saved to {filename}")
                
            except Exception as e:
                print(f"Error running {model_name}: {str(e)}")
                continue
        
        self.models_results = results
        print(f"Tempo para rodar todos os modelos: {time.time() - start_time:.2f} segundos")
        return results
    
    def hyperparameter_grid_search(self, model_name: str, save_results: bool = True) -> pd.DataFrame:
        """
        Realiza a busca para os hiperparâmetros de um modelo específico. Ele vai iterar sobre todas as combinações possíveis
        de hiperparâmetros (especificados no param_grids) e vai rodar o modelo para cada combinação. Usei esse método para definir
        os melhores hiperparâmetros para cada modelo.
        
        Args:
            model_name: Nome do modelo ('lasso', 'adaptive_lasso', 'elastic_net', 'adaptive_elastic_net')
            save_results: Se devemos salvar os resultados em CSV
            
        Returns:
            DataFrame com os resultados da busca em grade
        """
        start_time = time.time()
        print(f"Iniciando busca em grade para os hiperparâmetros de {model_name}")
        
        # Carregando os dados uma vez para todas as buscas em grade
        # Use um tamanho de amostra razoável para as buscas em grade (pode ser ajustado)
        sample_size = 96  # Você pode modificar isso baseado nas suas necessidades
        X, y = self.load_data(sample_size=sample_size)
        
        # Abaixo estão as combinações possíveis de hiperparâmetros para cada modelo.
        param_grids = {
            'lasso': {
                'windows': [30, 36, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114, 120],
                'val_test_sizes': [12, 18, 24, 30, 36, 42, 48],
                'index_names': ['window_size', 'val_size'],
                'common_params': {
                    'alphas': np.logspace(-4, 4, 50),
                    'scale': True
                }
            },
            'elastic_net': {
                'windows': [36, 48, 60, 72, 96],
                'val_test_sizes': [12, 18, 24],
                'retune_every_total': [3, 4, 6, 8, 12],
                'val_splits': [2, 3],
                'gap': [1, 2],
                'index_names': ['window_size', 'val_size', 'val_splits', 'gap', 'retune_every'],
                'common_params': {
                    'l1_ratios': (0.1, 0.3, 0.5, 0.7, 0.9),
                    'alphas': None,
                    'scale': True,
                    'max_iter': 50000,
                    'tol': 1e-4,
                    'random_state': 42
                }
            },
            'adaptive_lasso': {
                'windows': [36, 48, 60, 72, 96],
                'val_test_sizes': [12, 18, 24],
                'retune_every_total': [3, 4, 6, 8, 12],
                'n_splits': [2, 3],
                'gap': [1, 2],
                'index_names': ['window_size', 'val_size', 'n_splits', 'gap', 'retune_every'],
                'common_params': {
                    'lambda1_weights': (1e-4, 1e-3, 1e-2, 1e-1),
                    'alphas': np.logspace(np.log10(7.86e-4), np.log10(1.2694e-2), 25),
                    'scale': True
                }
            },
            'adaptive_elastic_net': {
                'windows': [36, 48, 60, 72, 96],
                'val_test_sizes': [12, 18, 24],
                'retune_every_total': [3, 4, 6, 8, 12],
                'val_splits': [2, 3],
                'gap': [1, 2],
                'index_names': ['window_size', 'val_size', 'val_splits', 'gap', 'retune_every'],
                'common_params': {
                    'l1_ratios': (0.1, 0.3, 0.5, 0.7, 0.9),
                    'alphas': None,
                    'scale': True,
                    'max_iter': 50000,
                    'tol': 1e-4,
                    'gamma': 1.0,
                    'eps': 1e-6,
                    'random_state': 42
                }
            }
        }
        
        if model_name not in param_grids:
            raise ValueError(f"Model {model_name} not supported. Choose from: {list(param_grids.keys())}")
        
        grid_config = param_grids[model_name]
        
        # Criando as combinações de parâmetros baseado no tipo de modelo
        if model_name == 'lasso':
            param_combinations = [(w, s) for w in grid_config['windows'] for s in grid_config['val_test_sizes'] if s < w]
            index = pd.MultiIndex.from_tuples(param_combinations, names=grid_config['index_names'])
        else:
            # Para modelos com grids de parâmetros mais complexos
            if model_name == 'adaptive_lasso':
                param_lists = [
                    grid_config['windows'],
                    grid_config['val_test_sizes'], 
                    grid_config['n_splits'],
                    grid_config['gap'],
                    grid_config['retune_every_total']
                ]
            else:  # elastic_net e adaptive_elastic_net
                param_lists = [
                    grid_config['windows'],
                    grid_config['val_test_sizes'],
                    grid_config['val_splits'],
                    grid_config['gap'],
                    grid_config['retune_every_total']
                ]
            
            # Filtrando as combinações onde val_test_size < window_size
            param_combinations = []
            for combo in pd.MultiIndex.from_product(param_lists, names=grid_config['index_names']):
                w, s = combo[0], combo[1]  # window_size, val_test_size
                if s < w:
                    param_combinations.append(combo)
            
            index = pd.MultiIndex.from_tuples(param_combinations, names=grid_config['index_names'])
        
        # Inicializando o DataFrame com os resultados
        grid = pd.DataFrame(index=index, columns=['n', 'mae', 'mse', 'rmse', 'r2'], dtype=float)
        
        print(f"Testing {len(grid)} parameter combinations for {model_name}")
        
        # Loop de busca em grade
        total_combinations = len(grid)
        successful_runs = 0
        
        for i, params in enumerate(grid.index):
            try:
                if model_name == 'lasso':
                    w, s = params
                    result = self.lasso_backtest(
                        window_size=w,
                        val_size=s,
                        **grid_config['common_params']
                    )
                elif model_name == 'adaptive_lasso':
                    w, s, n, g, r = params
                    result = self.adaptive_lasso_backtest(
                        window_size=w,
                        val_size=s,
                        n_splits=n,
                        gap=g,
                        retune_every=r,
                        **grid_config['common_params']
                    )
                elif model_name == 'elastic_net':
                    w, s, v, g, r = params
                    result = self.elastic_net_backtest(
                        window_size=w,
                        val_size=s,
                        val_splits=v,
                        gap=g,
                        retune_every=r,
                        **grid_config['common_params']
                    )
                elif model_name == 'adaptive_elastic_net':
                    w, s, v, g, r = params
                    result = self.adaptive_elastic_net_backtest(
                        window_size=w,
                        val_size=s,
                        val_splits=v,
                        gap=g,
                        retune_every=r,
                        **grid_config['common_params']
                    )
                
                # Calculando as métricas
                metrics = self.get_metrics_from_results(result)
                grid.loc[params, ['n', 'mae', 'mse', 'rmse', 'r2']] = metrics
                successful_runs += 1
                
                if (i + 1) % 10 == 0 or (i + 1) == total_combinations:
                    print(f"Progress: {i + 1}/{total_combinations} combinations tested. Successful: {successful_runs}")
                    
            except Exception as e:
                print(f"[WARN] Failed combination {params}: {str(e)}")
                grid.loc[params, ['n', 'mae', 'mse', 'rmse', 'r2']] = [np.nan] * 5
        
        print(f"\nGrid search completed in {time.time() - start_time:.2f} seconds")
        print(f"Successful runs: {successful_runs}/{total_combinations}")
        
        # Salvando os resultados
        if save_results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"hyperparameter_grid_{model_name}_{timestamp}.csv"
            grid.to_csv(filename)
            print(f"Grid search results saved to: {filename}")
        
        # Mostrando os melhores resultados
        valid_results = grid.dropna()
        if not valid_results.empty:
            best_mae = valid_results.loc[valid_results['mae'].idxmin()]
            print(f"\nBest parameters by MAE:")
            print(f"Parameters: {valid_results['mae'].idxmin()}")
            print(f"MAE: {best_mae['mae']:.6f}")
            print(f"RMSE: {best_mae['rmse']:.6f}")
            print(f"R²: {best_mae['r2']:.6f}")
        
        return grid

    def get_metrics_from_results(self, res: pd.DataFrame) -> List[float]:
        """
        Calcula as métricas a partir dos resultados do modelo. Método que vai ser usado no hyperparameter_grid_search.
        
        Args:
            res: DataFrame com as colunas 'y_true' e 'y_pred'
            
        Returns:
            Lista de métricas: [n, mae, mse, rmse, r2]
        """
        pair = res[['y_true', 'y_pred']].dropna()
        y_true = pair['y_true'].astype(float).to_numpy()
        y_pred = pair['y_pred'].astype(float).to_numpy()
        
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = (np.nan if np.isclose(np.var(y_true, ddof=0), 0.0) else r2_score(y_true, y_pred))
        
        return [len(pair), mae, mse, rmse, r2]

    def average_models(self, models: List[str] = None) -> pd.DataFrame:
        """
        Cria previsões de ensemble a partir dos resultados dos modelos. Método que vai ser usado no run_models.
        
        Args:
            models: Lista de modelos para média (se None, usa todos os modelos disponíveis)
            
        Returns:
            DataFrame com as previsões médias e os valores reais
        """
        if not self.models_results:
            raise ValueError("No model results available. Run models first.")
        
        if models is None:
            models = list(self.models_results.keys())
        
        # Filtrando os modelos disponíveis
        available_models = []
        model_dfs = []
        
        for model_name in models:
            if model_name in self.models_results and self.models_results[model_name] is not None:
                df = self.models_results[model_name]
                if not df.empty and 'y_pred' in df.columns:
                    available_models.append(model_name)
                    model_dfs.append(df[['y_true', 'y_pred']].copy())
        
        if len(available_models) < 2:
            raise ValueError(f"Need at least 2 models to average. Available: {available_models}")
        
        print(f"Averaging predictions from models: {available_models}")
        
        # Encontrando as datas comuns entre todos os modelos
        common_index = model_dfs[0].index
        for df in model_dfs[1:]:
            common_index = common_index.intersection(df.index)
        
        if len(common_index) == 0:
            raise ValueError("No common dates found across model results")
        
        # Criando as previsões médias
        y_true_values = model_dfs[0].loc[common_index, 'y_true']
        y_pred_sum = pd.Series(0.0, index=common_index)
        
        for df in model_dfs:
            y_pred_sum += df.loc[common_index, 'y_pred']
        
        y_pred_avg = y_pred_sum / len(model_dfs)
        
        # Criando o DataFrame com os resultados
        average_results = pd.DataFrame({
            'y_true': y_true_values,
            'y_pred': y_pred_avg,
            'models_used': f"{'+'.join(available_models)}",
            'n_models': len(available_models)
        }, index=common_index)
        
        # Calculando e imprimindo as métricas
        mse = mean_squared_error(average_results['y_true'], average_results['y_pred'])
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(average_results['y_true'], average_results['y_pred'])
        r2 = r2_score(average_results['y_true'], average_results['y_pred'])
        
        print(f"Ensemble Average - MSE={mse:.6f} | RMSE={rmse:.6f} | MAE={mae:.6f} | R²={r2:.6f}")
        print(f"Number of observations: {len(average_results)}")
        
        # Armazenando os resultados para comparação
        self.models_results['average'] = average_results
        
        return average_results
    
    def median_models(self, models: List[str] = None) -> pd.DataFrame:
        """
        Cria previsões de ensemble a partir dos resultados dos modelos. Método que vai ser usado no run_models.
        
        Args:
            models: Lista de modelos para média (se None, usa todos os modelos disponíveis)
            
        Returns:
            DataFrame com as previsões medianas e os valores reais
        """
        if not self.models_results:
            raise ValueError("No model results available. Run models first.")
        
        if models is None:
            models = list(self.models_results.keys())
            # Removendo qualquer entrada de ensemble existente para evitar recursão
            models = [m for m in models if not m.startswith(('average', 'median'))]
        
        # Filtrando os modelos disponíveis
        available_models = []
        model_dfs = []
        
        for model_name in models:
            if model_name in self.models_results and self.models_results[model_name] is not None:
                df = self.models_results[model_name]
                if not df.empty and 'y_pred' in df.columns:
                    available_models.append(model_name)
                    model_dfs.append(df[['y_true', 'y_pred']].copy())
        
        if len(available_models) < 2:
            raise ValueError(f"Need at least 2 models for median ensemble. Available: {available_models}")
        
        print(f"Creating median ensemble from models: {available_models}")
        
        # Encontrando as datas comuns entre todos os modelos
        common_index = model_dfs[0].index
        for df in model_dfs[1:]:
            common_index = common_index.intersection(df.index)
        
        if len(common_index) == 0:
            raise ValueError("No common dates found across model results")
        
        # Criando a matriz de previsões para o cálculo da mediana
        predictions_matrix = pd.DataFrame(index=common_index)
        for i, df in enumerate(model_dfs):
            predictions_matrix[f'model_{i}'] = df.loc[common_index, 'y_pred']
        
        # Calculando a mediana entre os modelos para cada data
        y_pred_median = predictions_matrix.median(axis=1)
        y_true_values = model_dfs[0].loc[common_index, 'y_true']
        
        # Criando o DataFrame com os resultados
        median_results = pd.DataFrame({
            'y_true': y_true_values,
            'y_pred': y_pred_median,
            'models_used': f"{'+'.join(available_models)}",
            'n_models': len(available_models)
        }, index=common_index)
        
        # Calculando e imprimindo as métricas
        mse = mean_squared_error(median_results['y_true'], median_results['y_pred'])
        rmse = np.sqrt(mse) # raiz quadrada do erro quadrático médio
        mae = mean_absolute_error(median_results['y_true'], median_results['y_pred'])
        r2 = r2_score(median_results['y_true'], median_results['y_pred'])
        
        print(f"Ensemble Median - MSE={mse:.6f} | RMSE={rmse:.6f} | MAE={mae:.6f} | R²={r2:.6f}")
        print(f"Number of observations: {len(median_results)}")
        
        # Armazenando os resultados para comparação
        self.models_results['median'] = median_results
        
        return median_results

    
    def compare_models(self, results: Dict[str, pd.DataFrame] = None) -> pd.DataFrame:
        """
        Compara as métricas de desempenho entre os modelos.
        
        Args:
            results: Dicionário com os resultados dos modelos (se None, usa os resultados da última execução)
            
        Returns:
            DataFrame com as métricas de comparação
        """
        if results is None:
            results = self.models_results
        
        if not results:
            raise ValueError("No results available. Run models first.")
        
        comparison = []
        
        for model_name, df in results.items():
            if df is not None and not df.empty:
                y_true = df['y_true'].astype(float)
                y_pred = df['y_pred'].astype(float)
                
                mse = mean_squared_error(y_true, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)
                
                comparison.append({
                    'Model': model_name,
                    'MAE': mae,
                    'MSE': mse,
                    'RMSE': rmse,
                    'R²': r2,
                    'N_obs': len(df)
                })
        
        comparison_df = pd.DataFrame(comparison).set_index('Model')
        comparison_df = comparison_df.sort_values('MAE')
        
        print("\nModel Comparison (sorted by MAE):")
        print("="*60)
        print(comparison_df.round(6))
        
        return comparison_df
    
    def plot_results(self, 
                    results: Dict[str, pd.DataFrame] = None,
                    models: List[str] = None,
                    figsize: Tuple[int, int] = (18, 12),
                    compare_focus: bool = True) -> None:
        """
        Plota os resultados da comparação entre os modelos.
        
        Args:
            results: Dicionário com os resultados dos modelos (se None, usa os resultados da última execução)
            models: Lista de modelos para plotar (se None, plota todos os modelos disponíveis)
            figsize: Tamanho da figura para o plot
            compare_focus: Se deve comparar com o Focus ou não
        """
        if results is None:
            results = self.models_results
        
        if not results:
            raise ValueError("No results available. Run models first.")
        
        if models is None:
            models = list(results.keys())
        
        # Filter results for requested models
        plot_results = {k: v for k, v in results.items() if k in models and v is not None}
        
        if not plot_results:
            raise ValueError("No valid results found for requested models.")
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        model_names = {
            'lasso': 'Lasso',
            'adaptive_lasso': 'Adaptive Lasso', 
            'elastic_net': 'Elastic Net',
            'adaptive_elastic_net': 'Adaptive Elastic Net',
            'average': 'Média dos Modelos',
            'median': 'Mediana dos Modelos'
        }
        
        for idx, (model_key, df) in enumerate(plot_results.items()):
            if idx >= 6:  # Maximum 5 subplots
                break
                
            ax = axes[idx]
            
            y_true = df['y_true'].astype(float)
            y_pred = df['y_pred'].astype(float)

            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)

            ax.plot(df.index, y_true, label='Real', marker='o', linewidth=2, markersize=3)
            ax.plot(df.index, y_pred, label='Predição', marker='o', linewidth=1.6, markersize=3)
            if compare_focus:
                try:
                    focus_df = pd.read_csv('df_focus_2010.csv', index_col='Date')
                    focus_df.index = pd.to_datetime(focus_df.index, format='%Y-%m-%d')
                    
                    # Encontrar apenas as datas que existem em ambos os DataFrames
                    common_dates = df.index.intersection(focus_df.index)
                    
                    if len(common_dates) > 0:
                        # Usar apenas as datas comuns
                        focus_subset = focus_df.loc[common_dates]
                        df_subset_dates = df.index[df.index.isin(common_dates)]
                        
                        ax.plot(df_subset_dates, focus_subset['ipca_expec_media'], 
                            label='Focus Media', marker='o', linewidth=1.6, markersize=3)
                    else:
                        print("Nenhuma data em comum entre os DataFrames. Pulando comparação com Focus.")
                        
                except Exception as e:
                    print(f"Erro ao carregar dados do Focus: {e}")
                    print("Continuando sem comparação com Focus...")
                
            ax.set_title(f'{model_names.get(model_key, model_key)}\nMAE={mae:.3f} | RMSE={rmse:.3f} | R²={r2:.3f}')
            ax.set_xlabel('Data')
            ax.set_ylabel('IPCA (m/m)')
            ax.legend()
            ax.grid(alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(plot_results), 6):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.show()


def main():
    """Example usage of the consolidated models."""
    
    # Initialize the model runner
    runner = IPCATotalModelRunner()

    """
    CASO QUEIRA TESTAR OS MELHORES HIPERPARAMETROS, DESCOMENTE AS LINHAS ABAIXO E COMENTE AS LINHAS ACIMA
    """
    #lasso_grid = runner.hyperparameter_grid_search('lasso')
    #adaptive_lasso_grid = runner.hyperparameter_grid_search('adaptive_lasso')
    #elastic_net_grid = runner.hyperparameter_grid_search('elastic_net')
    #adaptive_elastic_net_grid = runner.hyperparameter_grid_search('adaptive_elastic_net')

    #print(lasso_grid)
    #print(adaptive_lasso_grid)
    #print(elastic_net_grid)
    #print(adaptive_elastic_net_grid)

    # Example 1: Run all models with default parameters
    print("Rodando todos os modelos com os parâmetros padrão")
    results = runner.run_models(models=['lasso', 'adaptive_lasso', 'elastic_net', 'adaptive_elastic_net'])

    # Create ensemble average
    print("\n" + "="*60)
    print("Creating ensemble average of all models")
    try:
        average_results = runner.average_models(models=['lasso', 'adaptive_lasso', 'elastic_net', 'adaptive_elastic_net'])
        print("Ensemble average created successfully!")
    except Exception as e:
        print(f"Error creating ensemble average: {str(e)}")
    
    # Create ensemble median
    print("\n" + "="*60)
    print("Creating ensemble MEDIAN of all models")
    try:
        median_results = runner.median_models(models=['lasso', 'adaptive_lasso', 'elastic_net', 'adaptive_elastic_net'])
        print("Ensemble median created successfully!")
    except Exception as e:
        print(f"Error creating ensemble median: {str(e)}")
    
    # Compare models (including average)
    print("\n" + "="*60)
    print("Comparing all models including ensemble")
    comparison = runner.compare_models()
    
    # Plot results (including average)
    print("\n" + "="*60)
    print("Plotting results")
    
    # Plot results
    runner.plot_results(results)
    
    """
    # Example 2: Run specific models with custom parameters
    
    print("\n" + "="*60)
    print("Example 2: Running specific models with custom parameters")
    
    custom_params = {
        'lasso': {'window_size': 72, 'val_size': 24},
        'elastic_net': {'window_size': 60, 'retune_every': 4}
    }
    
    results_custom = runner.run_models(
        models=['lasso', 'elastic_net'],
        use_default_params=False,
        custom_params=custom_params,
        start_date='2010-01-01',
        end_date='2023-12-31'
    )
    
    # Compare custom results
    comparison_custom = runner.compare_models(results_custom)"""


if __name__ == "__main__":
    main()