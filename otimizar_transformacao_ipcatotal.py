import pandas as pd
import numpy as np
import bcb_dados_preprocessing
import ibge_dados_preprocessing
import ipca_boletim_focus
from bcb import sgs

import warnings
#Ignorando warnings de NaN porque eu já sei que eles acontecem
warnings.filterwarnings('ignore', 
                       category=RuntimeWarning, 
                       message='invalid value encountered in reduce')


"""
#Esse documento vai ser usado para identificar qual é a melhor transformação para cada variável
#Isso vai ser definido utilizando a correlação de Pearson, e a melhor transformação será a que tiver a maior correlação com o IPCA
#O IPCA é a variável alvo, e as outras são as variáveis independentes

#A primeira função vai gerar as dfs defasadas, de acordo com o lag definido em lags_series, usando apenas os dados do BCB
#É importante porque essa vai ser a maneira que eu vou categorizar as variáveis independentes para encontrar as melhores transformações
#Essa função também vai fazer a junção entre a df defasada do BCB (get_df_por_lag) e a df defasada do IBGE (get_ibge_lag1) - as duas têm o mesmo lag 1

#Essa função acima vai ser usada para criar as dfs defasadas, e vai ser puxada dentro das funções principais (de transformações), que são descritas abaixo

#Mas o cerne do documento são as três últimas funções, que juntas vão ser usadas para encontrar a melhor transformação para cada variável

#A primeira (transformacoes_lag) vai produzir, para uma df especificada, uma tabela com todas as transformações possíveis

#A segunda (transformacoes_total) vai iterar sobre todas as dfs defasadas, aplicando a função transformacoes_lag para cada uma delas

#A terceira (melhores_transformacoes_cada_variavel) vai pegar o resultado da função transformacoes_total, e vai encontrar a melhor transformação para cada variável
#A melhor transformação vai ser a que tiver a maior correlação (em valor absoluto) com o IPCA

#O resultado final será uma tabela com a melhor transformação para cada variável, para cada lag
"""

def get_df_por_lag():
    #Criando o df_final e os dfs de cada categoria
    df_bcb = bcb_dados_preprocessing.baixar_dfs_categorias()

    #Dicionário de lags conforme dados do Victor
    lags_series = {
        'ipca15': 0,
        'ipca_expec_media': 0,
        'ipca_expec_mediana': 0,
        'ipca_expec_std': 0,

        # IPCA componentes (lag 1)
        'ipca_alimentacao_e_bebidas': 1,
        'ipca_habitacao': 1,
        'ipca_artigos_de_residencia': 1,
        'ipca_vestuario': 1,
        'ipca_transportes': 1,
        'ipca_comunicacao': 1,
        'ipca_saude_e_cuidados_pessoais': 1,
        'ipca_despesas_pessoais': 1,
        'ipca_educacao': 1,
        'ipca_comercializaveis': 1,
        'ipca_nao_comercializaveis': 1,
        'ipca_administrados': 1,
        'ipca_itens_livres': 1,
        
        # Índices gerais (lag 1)
        'igp_m': 1, 'igp_di': 1, 'igp_10': 1,
        'ipc_br': 1, 'ipc_fipe': 1, 'ipc_m': 1, 'ipc_br_nucleo': 1,
        'incc': 1, 'ipa_di': 1, 'ipa_m': 1,
        'icbr_total': 1, 'icbr_agro': 1, 'icbr_metal': 1,
        'icbr_energia': 1, 'icbr_dol_energia': 1, 'icbr_dol_metal': 1, 'icbr_dol_agro': 1,
        'icbr_dol_total': 1, 'pib': 1, 'selic_acumulada_mensal': 1,
        'usdbr_fim_de_periodo': 1, 'usdbr_media_do_periodo': 1,
        'salario_minimo': 1, 'capacidade_util_industria_manufatura': 1,
        'tjlp': 1, 'producao_aco': 1, 

        # Monetário, crédito, dívida etc (lag 2)
        'base_monetaria_fim_de_periodo': 2, 'm1': 2, 'm2': 2,
        'm3': 2, 'm4': 2, 'producao_autoveiculos': 2, 'venda_autoveiculos': 2,
        'household_gross_disposable_national_income': 2, 'saldo_deposito_poupanca': 2, 
        'saldo_operacoes_credito_atividade_economica': 2, 
        'divida_liquida_consolidada_pib': 2, 'divida_liquida_consolidada_rs': 2, 'divida_liquida_governos_federais_pib': 2, 'divida_liquida_governos_federal_rs': 2,
        'divida_liquida_governos_estaduais_pib': 2, 'divida_liquida_governos_estaduais_rs': 2, 'divida_liquida_governos_municipais_pib': 2, 'divida_liquida_governos_municipais_rs': 2,
        'divida_bruta_governo_metodologia_2007': 2, 
        'titulos_governo_total_emitido': 2, 'titulos_governo_total_em_mercado': 2,
        'prazo_medio_titulos_governo': 2, 'duracao_media_titulos_governo': 2,
        'saldo_conta_corrente_us_mi': 2, 'saldo_balanca_comercial_us_mi': 2,
        'bens_exportados_us_mi': 2, 'bens_importados_us_mi': 2,
        'resultado_primario_fluxo_mensal_corrente_consolidado': 2,

        #Removidos pelo fato de não termos series antigas o suficiente
        #'saldo_operacoes_credito_servicos': 2, removido porque serie começa em 2012 apenas
        #'divida_bruta_governo_metodologia_2008': 2, removido porque serie começa em 2008  apenas


        # Atividade, energia, confiança etc (lag 3)
        'ibc_br_sazonal': 3,
        'consumo_energia_eletrica_comercial': 3,
        'consumo_energia_eletrica_residencial': 3,
        'consumo_energia_eletrica_industrial': 3,
        'consumo_energia_eletrica_total': 3,
        'fecomercio_confianca_consumidor': 3,
        'fecomercio_indice_expectativas_futuras': 3,
        'fecomercio_indice_condicoes_economicas_atuais': 3,
        'household_debt_to_income': 3,
        'household_debt_without_mortgage': 3,
        'indice_taxa_cambio_efetiva_real_ipca': 3
    }

    #Criando os dfs defasados, que vão ser preenchidos com os dados dentro da df_final
    #A defasagem de cada variável é definida no lags_series, e o for loop vai preencher cada df com os dados defasados
    df_lag0_bcb, df_lag1_bcb, df_lag2_bcb, df_lag3_final = pd.DataFrame(index=df_bcb.index), pd.DataFrame(index=df_bcb.index), pd.DataFrame(index=df_bcb.index), pd.DataFrame(index=df_bcb.index)

    #Preenchendo cada df com as colunas defasadas
    for col in df_bcb.columns:
        if col != 'ipca_total':  # IPCA é a variável alvo, não precisa de lag
            lag = lags_series.get(col)
            if lag == 0:
                df_lag0_bcb[col] = df_bcb[col].shift(0)
            elif lag == 1:
                df_lag1_bcb[col] = df_bcb[col].shift(1)
            elif lag == 2:
                df_lag2_bcb[col] = df_bcb[col].shift(2)
            elif lag == 3:
                df_lag3_final[col] = df_bcb[col].shift(3)

    target_series = df_bcb['ipca_total']

    #Adicionando a variável IPCA (target) sem lag em todas as dfs
    #Lembrando que a coluna IPCA não está em nenhum df_lag ainda, já que não foi adicionada no loop anterior

    #Adicionando a expectativa de inflação do mês vigente no Boletim Focus do BCB
    df_focus = ipca_boletim_focus.get_ipca_ultima_expectativa_mensal()
    df_lag0_final = df_lag0_bcb.merge(df_focus, on='Date', how='left')

    # Definir Data como índice novamente
    df_lag0_final = df_lag0_final.set_index('Date')
    
    # Ordenar por data
    df_lag0_final = df_lag0_final.sort_index()

    #Fazendo o merge com a df_lag1_bcb

    #Pegando a df defasada do IBGE
    df_lag1_ibge = ibge_dados_preprocessing.get_ibge_lag1()

    #Verificando os nomes dos índices -- isso estava dando erro na hora do merge
    print(f"Nome do índice BCB: {df_lag1_bcb.index.name}")
    print(f"Nome do índice IBGE: {df_lag1_ibge.index.name}") 
    
    # Resetar o índice para ter a coluna Data disponível para merge
    df_lag1_bcb_reset = df_lag1_bcb.reset_index()
    df_lag1_ibge_reset = df_lag1_ibge.reset_index()
    
    # Verificar as colunas após reset_index
    print(f"Colunas BCB após reset: {list(df_lag1_bcb_reset.columns)}")
    print(f"Colunas IBGE após reset: {list(df_lag1_ibge_reset.columns)}")
    
    # Renomear a coluna de data do BCB para 'Data' se necessário
    """if 'Date' in df_lag1_bcb_reset.columns:
        df_lag1_bcb_reset = df_lag1_bcb_reset.rename(columns={'Date': 'Data'})"""
    
    # Para o IBGE, remover a coluna 'index' e manter apenas 'Data'
    if 'index' in df_lag1_ibge_reset.columns:
        df_lag1_ibge_reset = df_lag1_ibge_reset.drop(columns=['index'])
    
    # Verificar as colunas após limpeza
    print(f"Colunas BCB após limpeza: {list(df_lag1_bcb_reset.columns)}")
    print(f"Colunas IBGE após limpeza: {list(df_lag1_ibge_reset.columns)}")
    
    # Fazer o merge pela coluna Data
    df_lag1_final = df_lag1_bcb_reset.merge(df_lag1_ibge_reset, on='Date', how='outer')
    
    # Definir Data como índice novamente
    df_lag1_final = df_lag1_final.set_index('Date')

    # Ordenar por data
    df_lag1_final = df_lag1_final.sort_index()

    df_lag2_ibge = ibge_dados_preprocessing.get_ibge_lag2()

    df_lag2_bcb_reset = df_lag2_bcb.reset_index()
    df_lag2_ibge_reset = df_lag2_ibge.reset_index()

    if 'index' in df_lag2_ibge_reset.columns:
        df_lag2_ibge_reset = df_lag2_ibge_reset.drop(columns=['index'])

    df_lag2_final = df_lag2_bcb_reset.merge(df_lag2_ibge_reset, on='Date', how='outer')

    df_lag2_final = df_lag2_final.set_index('Date')

    df_lag2_final = df_lag2_final.sort_index()

    return df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series

#Pegando a df com lags, sem transformações
#Vamos ver as transformações possíveis
dict_transformacoes = {
    'original': lambda x: x,
    'diff': lambda x: x.diff(),
    'diff_2': lambda x: x.diff().diff(),
    'log': lambda x: np.log(x.clip(lower=0.001)),  # evita log de negativo
    'diff_log': lambda x: np.log1p(x.clip(lower=0)).diff(),
    'diff_2_log': lambda x: np.log1p(x.clip(lower=0)).diff().diff(),
    'diff_3_log': lambda x: np.log1p(x.clip(lower=0)).diff().diff().diff(),
    'pct_change_diff': lambda x: (x.pct_change(fill_method=None)).diff(),
}



"""
IMPORTANTE: Fazendo uma df com todas as dfs defasadas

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

# Salvar
df_sem_transformacoes.to_csv('df_sem_transformacoes.csv', index=False)"""

#Depois de todos os lags estarem prontos, vamos ver quais transformações são necessárias para o modelo
#Função que testa todas as transformações possíveis, calcula a correlação de pearson com o target (IPCA) e armazena esse resultado em uma df
def get_transformacoes_por_lag(df_lag, target_series):
    # Lista para armazenar todos os resultados
    todos_resultados = []
    
    # Loop sobre cada coluna (exceto a target)
    for coluna in df_lag.columns:
            #Pegando cada transformação dentro do dicionário de transformações e iterando sobre elas
            #Lembrando que o dicionário está armazenando a função de cada trasformação...
            #... em lambda, ou seja, a função de cada transformação está armazenada em cada item do dicionário

            #Lambda é uma função anônima, simples e prática para criar funções de uma só vez

            #loop interno de transformações
        for nome_transformacao, funcao_transformacao in dict_transformacoes.items():
            #para a segunda linha do dicionario transformacoes, nome_transformacao será 'diff' e ...
            #... funcao_transformacao será a função lambda que acha a diferença entre o valor atual e o valor anterior
            try:
                #Aplicando a função de transformação (lembrando que o dicionário está armazenando a função lambda de cada transformação)
                serie_transformada = funcao_transformacao(df_lag[coluna])

                # Align indices and drop NaN values
                common_index = serie_transformada.index.intersection(target_series.index)
                serie_clean = serie_transformada.loc[common_index].dropna()
                target_clean = target_series.loc[serie_clean.index]

                # Only calculate correlation if we have enough data points
                if len(serie_clean) > 30:  # Minimum threshold
                    correlacao = serie_clean.corr(target_clean)
                else:
                    correlacao = np.nan

                #Armazenando a correlação de cada transformação para cada variável
                todos_resultados.append({
                    'variavel': coluna,
                    'transformacao': nome_transformacao,
                    'correlacao': correlacao
                })
                
            except Exception as e:
                print(f"Erro ao processar {coluna} com transformação {nome_transformacao}: {e}")
                todos_resultados.append({
                    'variavel': coluna,
                    'transformacao': nome_transformacao,
                    'correlacao': np.nan
                })

    # Converter para DataFrame para facilitar a análise
    df_resultados = pd.DataFrame(todos_resultados)
    
    # Encontrar a melhor transformação para cada variável
    df_resultados['correlacao_abs'] = df_resultados['correlacao'].abs()

    return df_resultados

#Função que vai usar a função transformacoes_lag para cada lag
#Funçãozinha só para iterar sobre os diferentes lags e aplicar a get_transformacoes_por_lag para cada um deles
def get_transformacoes_total(df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series):
    resultados_transformacoes = []

    # Os DataFrames do BCB já vêm com índice definido, então não precisamos limpar
    # Apenas o df_lag1_final precisa ser processado
    df_lag1_final = df_lag1_final.dropna()
    df_lag1_final = df_lag1_final.sort_index()

    dfs_lags = [df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final]

    #Como estão sendo salvos de 0 a 3, vamos iterar sobre os dfs_lags
    for i, df_lag in enumerate(dfs_lags):
        #Aplicando a função transformacoes_lag para cada arquivo lag
        df_resultados_lag = get_transformacoes_por_lag(df_lag, target_series)

        #Salvando os resultados em CSV de cada arquivo lag
        #df_resultados_lag.to_csv(f'resultados_transformacoes_lag{i}.csv', index=False)
        resultados_transformacoes.append(df_resultados_lag)

    return resultados_transformacoes

#Pegando a transformação com maior correlação para cada variável
def get_melhores_transformacoes_cada_variavel(df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series):
    resultados_transformacoes = get_transformacoes_total(df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series)

    melhores_transformacoes_total = pd.DataFrame()
    
    for i, df_resultados_lag in enumerate(resultados_transformacoes):
        #Marcando o lag atual
        df_resultados_lag['lag'] = i

        # Usar a coluna 'correlacao_abs' para encontrar a maior correlação absoluta
        melhores = df_resultados_lag.loc[
            df_resultados_lag.groupby("variavel")["correlacao_abs"].idxmax()
        ]

        # Salvar arquivo separado para cada lag
        #melhores_transformacoes_cada_variavel.to_csv(f'melhores_transformacoes_lag{i}.csv', index=False)
        
        #print(f"Melhores transformações para lag {i} salvas em 'melhores_transformacoes_lag{i}.csv'")
        
        melhores_transformacoes_total = pd.concat([melhores_transformacoes_total, melhores])

    return melhores_transformacoes_total

#melhores_transformacoes_total = get_melhores_transformacoes_cada_variavel(df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series)
#melhores_transformacoes_total.to_csv('melhores_transformacoes_total.csv', index=False)

# Função principal: monta o DataFrame final X com todas as variáveis já transformadas e defasadas corretamente
def get_df_final_transformado(df_lag0, df_lag1, df_lag2, df_lag3, df_melhores_transformacoes):
    #A df_melhores_transformacoes é a que mostra qual é o melhor tipo de transformação para cada variável
    #Uma tabela que vai ser usada para designar a melhor transformação

    
    # Mapeamento de lag para os DataFrames correspondentes
    dict_lags_df = {0: df_lag0, 1: df_lag1, 2: df_lag2, 3: df_lag3}
    
    # DataFrame final consolidado
    df_transformado = pd.DataFrame()

    # Iterar pelas melhores transformações
    for _, row in df_melhores_transformacoes.iterrows():
        variavel = row['variavel']
        transformacao = row['transformacao']
        lag = int(row['lag'])

        try:
            # Buscar a série no DataFrame correto conforme o lag
            df_lag = dict_lags_df[lag]

            if variavel in df_lag.columns and transformacao in dict_transformacoes:
                serie_original = df_lag[variavel]
                serie_transformada = dict_transformacoes[transformacao](serie_original)
                nome_coluna = f"{variavel}_{transformacao}_lag{lag}"
                df_transformado[nome_coluna] = serie_transformada
            else:
                print(f"[AVISO] Variável '{variavel}' ou transformação '{transformacao}' não encontrada.")

        except Exception as e:
            print(f"[ERRO] Erro ao processar {variavel} com {transformacao} (lag {lag}): {e}")
    
    df_transformado.index.name = "Date"

    #Puxando apenas as datas de 2005-01-01 em diante
    df_transformado = df_transformado[df_transformado.index >= "2005-01-01"]

    return df_transformado

"""df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series = get_df_por_lag()
melhores_transformacoes_total = get_melhores_transformacoes_cada_variavel(df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, target_series)
df_final_transformado = get_df_final_transformado(df_lag0_final, df_lag1_final, df_lag2_final, df_lag3_final, melhores_transformacoes_total)
df_final_transformado.to_csv('df_final_transformado_2005_new.csv', index=True)"""