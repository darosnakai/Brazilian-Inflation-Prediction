#Importando as bibliotecas necessárias
import pandas as pd
from bcb import Expectativas #biblioteca pega dados de expectativas (boletim focus)
from bcb import sgs #biblioteca pega dados time-series do Banco Central
import requests
import os

"""
#Esse documento python serve para salvar os dados do BCB em df, ou em CSV, de acordo com as preferências do usuário
#(Código pode ser modificado para baixá-los em CSV)
#Código foi feito de maneira mais automatizada possível, por mais que não seja tão eficiente

#Observe que as variáveis estão divididas em categorias, e cada categoria é uma chave no dicionário categorias...
#... e cada lista (valores) corresponde aos códigos das séries temporais do BCB correspondentes a cada categoria
#Isso torna o código automatizado, por mais que eu acredite que ainda há espaço para melhorias no âmbito de eficiência
#(por exemplo, o código demora cerca de 40 segundos para baixar todos os dados)

#O segundo dicionário serve como um guia para cada um dos códigos do BCB, para que o usuário saiba o que cada variável representa
#Foi um tanto quanto trabalhoso encontrar cada um dos códigos, mas agora que estão disponíveis, facilita o uso futuro

#Em seguida temos a função que baixa cada uma das séries temporais do BCB, e as salva em um df (de acordo com as categorias definidas)

#Depois criei um for loop para baixar os dados de cada categoria, e salvar em um df (df_final)
#Esse df_final é importante porque vai ser usado para criar os dfs defasados futuramente (isso vai ser feito no documento otimizar_transformacao.py)
"""
def get_categorias():
    #Separando as variáveis em categorias
    categorias = {  
        'IGP': [189, 190, 7447],
        'IPC': [191, 193, 7453, 4467],
        'INCC': [192],
        'IPA': [225, 7450],
        'base_monetaria': [1788, 27791, 27810, 27813, 27815],
        'IPCA': [1635, 1636, 1637, 1638, 1639, 1640, 1641, 1642, 1643, 4447, 4448, 11428, 7478, 4449, 433],
        'ICBR': [27574, 27575, 27576, 27577, 29039, 29040, 29041, 29042],
        'PIB': [4380],
        'IBC-BR': [24364],
        'Energia': [1402, 1403, 1404, 1406],
        'Fecomercio': [4393, 4394, 4395],
        'divida': [4513, 4504, 4507, 4508, 4478, 4469, 4472, 4473, 4502],
        'titulos_gov': [2213, 2216, 10618, 10617],
        'balanca_comercial': [22701, 22704, 22708, 22709],
        'cambio': [3695, 3697],
        'credito': [20539],
        'endividamento': [29037, 29038, 29023],
        'selic': [4390],
        'aco_veiculos': [7357, 1373, 1378],
        'variados': [1619, 1835, 256, 4649, 11752, 24352]
    }

    #Nome descritivo de cada código
    nomes_series = {
        189: 'igp_m',
        190: 'igp_di',
        7447: 'igp_10',

        191: 'ipc_br',
        193: 'ipc_fipe',
        7453: 'ipc_m',
        4467: 'ipc_br_nucleo',

        192: 'incc',
        
        4380: 'pib',
        
        24364: 'ibc_br_sazonal',

        225: 'ipa_di',
        7450: 'ipa_m',

        27574: 'icbr_total',
        27575: 'icbr_agro',
        27576: 'icbr_metal',
        27577: 'icbr_energia',
        29039: 'icbr_dol_energia',
        29040: 'icbr_dol_metal',
        29041: 'icbr_dol_agro',
        29042: 'icbr_dol_total',

        1788: 'base_monetaria_fim_de_periodo',
        27791: 'm1',
        27810: 'm2',
        27813: 'm3',
        27815: 'm4',

        1635: 'ipca_alimentacao_e_bebidas',
        1636: 'ipca_habitacao',
        1637: 'ipca_artigos_de_residencia',
        1638: 'ipca_vestuario',
        1639: 'ipca_transportes',
        1640: 'ipca_comunicacao',
        1641: 'ipca_saude_e_cuidados_pessoais',
        1642: 'ipca_despesas_pessoais',
        1643: 'ipca_educacao',
        4447: 'ipca_comercializaveis',
        4448: 'ipca_nao_comercializaveis',
        11428: 'ipca_itens_livres',
        7478: 'ipca15',
        4449: 'ipca_administrados',
        433: 'ipca_total',

        #Descomente acima se for para calcular o IPCA Livres (sem o ipca administrados)
        
        1402: 'consumo_energia_eletrica_comercial',
        1403: 'consumo_energia_eletrica_residencial',
        1404: 'consumo_energia_eletrica_industrial',
        1406: 'consumo_energia_eletrica_total',

        4393: 'fecomercio_confianca_consumidor',
        4394: 'fecomercio_indice_condicoes_economicas_atuais',
        4395: 'fecomercio_indice_expectativas_futuras',

        4513: 'divida_liquida_consolidada_pib',
        4504: 'divida_liquida_governos_federais_pib',
        4507: 'divida_liquida_governos_estaduais_pib',
        4508: 'divida_liquida_governos_municipais_pib',
        4478: 'divida_liquida_consolidada_rs',
        4469: 'divida_liquida_governos_federal_rs',
        4472: 'divida_liquida_governos_estaduais_rs',
        4473: 'divida_liquida_governos_municipais_rs',
        4502: 'divida_bruta_governo_metodologia_2007',
        
        #13761: 'divida_bruta_governo_metodologia_2008',
        #Removido porque serie começa em 2008 apenas

        2213: 'titulos_governo_total_emitido', 
        2216: 'titulos_governo_total_em_mercado',
        10618: 'prazo_medio_titulos_governo',
        10617: 'duracao_media_titulos_governo',

        22701: 'saldo_conta_corrente_us_mi',
        22704: 'saldo_balanca_comercial_us_mi',
        22708: 'bens_exportados_us_mi',
        22709: 'bens_importados_us_mi',

        3695: 'usdbr_fim_de_periodo',
        3697: 'usdbr_media_do_periodo',

        20539: 'saldo_operacoes_credito_atividade_economica',
        
        #22044: 'saldo_operacoes_credito_servicos',
        #Removido porque serie começa em 2012 apenas

        29037: 'household_debt_to_income',
        29038: 'household_debt_without_mortgage',
        29023: 'household_gross_disposable_national_income',

        4390: 'selic_acumulada_mensal',
        
        7357: 'producao_aco',
        1373: 'producao_autoveiculos',
        1378: 'venda_autoveiculos',

        1619: 'salario_minimo',
        1835: 'saldo_deposito_poupanca',
        256: 'tjlp',
        4649: 'resultado_primario_fluxo_mensal_corrente_consolidado',
        11752: 'indice_taxa_cambio_efetiva_real_ipca',
        24352: 'capacidade_util_industria_manufatura'
    }
    return categorias, nomes_series

#Data início de 2005-01-01, data que é a mais antiga possível para a maioria das séries
#pegando de 2004-10-01 porque temos que levar em consideração os possíveis lags 
def baixar_categoria_api(codigos, nomes_dict, data_inicio='2004-06-01'):
    frames = []
    for cod in codigos:
        nome = nomes_dict.get(cod, f'serie_{cod}')
        try:
            df = sgs.get(cod, start=data_inicio)
            df.columns = [nome]
            frames.append(df)
            print(f"[✓] Série {cod} ({nome}) baixada com sucesso.")
        except Exception as e:
            print(f"[X] Erro ao baixar {cod} ({nome}): {e}")
    if frames:
        return pd.concat(frames, axis=1)
    else:
        return pd.DataFrame()

#Função que baixa os dfs categorizados, e os salva em um df_final 
def baixar_dfs_categorias():
    
    #Função para buscar os dados utilizando a API do BCB - retorna os dicionários categorias e nomes_series
    categorias, nomes_series = get_categorias()

    print("Baixando dados do BCB...")
    print("=" * 50)
    
    #Baixando e salvando (em csv) os dados de cada categoria
    #DF que vai conter todos as dfs de cada categoria - vai ser usada para criar os dfs defasados (lag 0, 1, 2 e 3)
    df_final = pd.DataFrame()

    #Observe que a linha de salvar em csv está comentada, pois não é necessário salvar esses csvs, mas é interessante checar os csvs para ver se estão corretos
    for categoria in categorias:
        globals()[f'df_{categoria}'] = baixar_categoria_api(categorias[categoria], nomes_series)
        df_final = pd.concat([df_final, globals()[f'df_{categoria}']], axis=1)
        print(f'{categoria}: {len(globals()[f"df_{categoria}"].columns)} séries de {len(categorias[categoria])} séries totais. Total de observações: {len(globals()[f"df_{categoria}"])}')

        #Caso queira salvar em csv, descomente a linha abaixo
        #globals()[f'df_{categoria}'].to_csv(f"{categoria}.csv")
    
    print("=" * 50)

    return df_final

def get_ipca_total_y():
    ipca_y = sgs.get(433, start='2004-06-01')
    ipca_y.columns = ['ipca']
    return ipca_y

def get_ipca_livres_y():
    ipca_livres_y = sgs.get(11428, start='2004-06-01')
    ipca_livres_y.columns = ['ipca_livres']
    return ipca_livres_y

#df_ipca_livres = get_ipca_livres_y()

#df_ipca_livres.to_csv("df_ipca_livres_y.csv")

#baixar_dfs_categorias()