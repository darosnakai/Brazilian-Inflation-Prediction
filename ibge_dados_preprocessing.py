#Importando as bibliotecas necessárias
import pandas as pd
from bcb import Expectativas #biblioteca pega dados de expectativas (boletim focus)
from bcb import sgs #biblioteca pega dados time-series do Banco Central
import requests
import os

def get_pmc_mensal():
    """
    Obtém dados de PMC (Pesquisa Mensal de Comércio) por tipo de atividade do SIDRA/IBGE.
    
    Returns:
        pd.DataFrame: DataFrame consolidado com todos os tipos de atividade do PMC
    """
    #Dicionário com o grupo de atividades do PMC
    pmc_atividades = {
    "pmc_moveis_eletrodomesticos": 2759, #Mobiliário estava retornando nenhum dado, então usei o código 2759
    "pmc_combustiveis": 90671,          # Combustíveis
    "pmc_vestuario": 90673,          # Vestuário
    "pmc_supermercado": 103154,         # Supermercado
    "pmc_farmacia": 103155,       # Farmácia
    "pmc_livros": 103156,          # Livros
    "pmc_materiais_escritorio": 103157,       # Materiais de escritório
    "pmc_outros": 103158,     # Outros
    }

    #Colunas que não são necessárias - vamos manter somente:
    #unidade de medida, valor, mês e grupo de despesa
    colunas_descartar = ["NC", "NN", "MC", "MN", "D1C", "D1N", "D2N", "D3C", "D3N", "D4C", "D4N"]
    
    dataframes = [] #lista para armazenar os dataframes de cada grupo de despesa
    
    #Iterando sobre o dicionário e salvando os dados em um arquivo csv para cada grupo de despesa
    for grupo_nome, cod_atividade in pmc_atividades.items():
        try:
            #definindo o URL para pegar os dados do SIDRA
            #t/8883 - tabela 8883 - PMC tipos de atividades (variação mensal receita e volume)
            #n1/all significa que queremos todos os códigos do nível territorial escolhido (nível 1 - brasil)
            #p/all se refere ao período (todos os períodos da série - 2000/02 é o primeiro mês da série)
            #v/11708  PMC - Variação mês/mês imediatamente anterior, com ajuste sazonal (M/M-1)
            #c85 - código da atividade no SIDRA
            #c11046/56735 - código do tipo de índice no SIDRA/ 56735 - Índice de receita nominal de vendas no comércio varejista ampliado

            # URL corrigida para PMC - tabela 8883
            # Estrutura: t/8883/n1/all/p/all/v/11708/c85/{cod_atividade}/c11046/56735
            url = f"https://apisidra.ibge.gov.br/values/t/8883/n1/all/p/all/v/11708/c85/{cod_atividade}/c11046/56735"
            response = requests.get(url, verify=True)  # verify=False se der erro de SSL
            
            if response.status_code != 200:
                print(f"Erro ao obter dados para {grupo_nome}: Status {response.status_code}")
                continue
                
            data = response.json()

            #transformando a resposta em um dataframe
            df = pd.DataFrame(data[1:], columns=data[0])  # primeira linha são os nomes das colunas

            df.drop(columns=colunas_descartar, inplace=True, errors='ignore')#excluindo colunas que não são necessárias

            # Verifica se a coluna V existe e não está vazia
            if 'V' in df.columns and len(df) > 0:
                # Remove linhas onde o valor é '...' ou '-' (dados não disponíveis)
                df = df[(df['V'] != '...') & (df['V'] != '-')]
                
                if len(df) > 0:
                    try:
                        df["Valor"] = df["V"].str.replace(",", ".", regex=False).astype(float).round(2)#transformando a coluna V em float
                        df["Mês"] = pd.to_datetime(df["D2C"] + "01", format="%Y%m%d")#transformando a coluna D2C em datetime
                        df_final = df[["Mês", "Valor"]]  # apenas colunas úteis (mês e valor)
                        
                        # Filtrando dados a partir de 2005, data que é a mais antiga possível para a maioria das séries
                        df_final = df_final[df_final['Mês'] >= '2004-06-01']
                        
                        # Renomeando colunas
                        df_final.columns = ["Date", "Valor"]
                        
                        # Adicionando coluna com o nome do grupo
                        df_final[grupo_nome] = df_final["Valor"]
                        
                        # Mantendo apenas Data e a coluna do grupo
                        df_final = df_final[["Date", grupo_nome]]
                        
                        dataframes.append(df_final)
                        print(f"Dados obtidos para {grupo_nome}: {len(df_final)} registros")
                    except Exception as e:
                        print(f"   Erro ao processar valores para {grupo_nome}: {e}")
                        continue
                else:
                    print(f"   Nenhum dado válido encontrado para {grupo_nome}")
                    continue
            else:
                print(f"   Coluna 'V' não encontrada ou dados vazios para {grupo_nome}")
                continue
            
        except Exception as e:
            print(f"Erro ao processar {grupo_nome}: {e}")
            continue
    
    # Combinando todos os DataFrames em um único DataFrame
    if dataframes:
        # Começando com o primeiro DataFrame
        df_consolidado = dataframes[0]
        
        # Adicionando as outras colunas
        for df in dataframes[1:]:
            # Fazendo merge pela coluna Data
            df_consolidado = df_consolidado.merge(df, on='Date', how='outer')
        
        # Ordenando por data
        df_consolidado = df_consolidado.sort_values('Date')
        
        print(f"\nArquivo consolidado salvo: PMC.csv - {len(df_consolidado)} registros")
        print(f"Colunas: {list(df_consolidado.columns)}")
        
        return df_consolidado
    else:
        print("Nenhum dado foi obtido com sucesso")
        return pd.DataFrame()

#Salvando os dados do SIDRA - PIMPF (Produção Física Industrial)
def get_pimpf_geral():
    """
    Obtém dados de PIMPF (Produção Física Industrial) do SIDRA/IBGE.
    Tabela 8888 - Produção Física Industrial, por seções e atividades industriais
    Variável 11601 - PIMPF - Variação mês/mês imediatamente anterior, com ajuste sazonal (M/M-1) (%)
    C544/129314 - 1 Indústria geral
    
    Returns:
        pd.DataFrame: DataFrame com os dados de PIMPF
    """
    try:
        # URL para obter dados do PIMPF do SIDRA
        # t/8888 - tabela 8888 - Produção Física Industrial
        # n1/all - Brasil
        # p/all - todos os períodos
        # v/11601 - PIMPF - Variação mês/mês imediatamente anterior, com ajuste sazonal (M/M-1) (%)
        # c544/129314 - 1 Indústria geral
        url = "https://apisidra.ibge.gov.br/values/t/8888/n1/all/p/all/v/11601/c544/129314"
        
        response = requests.get(url, verify=True)
        
        if response.status_code != 200:
            print(f"Erro ao obter dados do PIMPF: Status {response.status_code}")
            return None
            
        data = response.json()
        
        # Criando DataFrame
        df = pd.DataFrame(data[1:], columns=data[0])
        
        # Colunas que não são necessárias
        colunas_descartar = ["NC", "NN", "MC", "MN", "D1C", "D1N", "D2N", "D3C", "D3N"]
        
        # Removendo colunas desnecessárias
        df.drop(columns=colunas_descartar, inplace=True, errors='ignore')
        
        # Verifica se a coluna V existe e não está vazia
        if 'V' in df.columns and len(df) > 0:
            # Remove linhas onde o valor é '...' ou '-' (dados não disponíveis)
            df = df[(df['V'] != '...') & (df['V'] != '-')]
            
            if len(df) > 0:
                # Convertendo valores
                df["Valor"] = df["V"].str.replace(",", ".", regex=False).astype(float).round(2)
                df["Mês"] = pd.to_datetime(df["D2C"] + "01", format="%Y%m%d")
                
                # Selecionando apenas colunas úteis
                df_final = df[["Mês", "Valor"]].copy()
                
                # Ordenando por data
                df_final = df_final.sort_values('Mês')

                # Filtrando dados a partir de 2005, data que é a mais antiga possível para a maioria das séries
                df_final = df_final[df_final['Mês'] >= '2004-06-01']
                
                # Renomeando colunas
                df_final.columns = ["Date", "PIMPF"]
                
                print(f"Dados de PIMPF obtidos com sucesso! Total de registros: {len(df_final)}")
                print(f"Período: {df_final['Date'].min()} até {df_final['Date'].max()}")
                
                return df_final
            else:
                print("Nenhum dado válido encontrado para PIMPF")
                return None
        else:
            print("Coluna 'V' não encontrada ou dados vazios para PIMPF")
            return None
            
    except Exception as e:
        print(f"Erro ao obter dados de PIMPF: {e}")
        return None

#Adicionando o lag 1 ao dataframe com todas as variáveis independentes
def get_ibge_lag1():
    df_pimpf = get_pimpf_geral()

    df_pimpf = df_pimpf.set_index("Date")
    start = df_pimpf.index.min()
    end   = df_pimpf.index.max() + pd.offsets.MonthBegin(1)  # adiciona um mês
    full_idx = pd.date_range(start, end, freq="MS")    # MS = mês-início
    df_pimpf = df_pimpf.reindex(full_idx)
    df_pimpf.index.name = "Date"

    cols_num = df_pimpf.select_dtypes(include=["float64","int64"]).columns
    df_pimpf[cols_num] = df_pimpf[cols_num].shift(1)

    return df_pimpf.reset_index()

def get_ibge_lag2():
    df_pmc   = get_pmc_mensal()

    df_pmc = df_pmc.set_index("Date")
    start = df_pmc.index.min()
    end   = df_pmc.index.max() + pd.offsets.MonthBegin(2)  # adiciona dois meses
    full_idx = pd.date_range(start, end, freq="MS")    # MS = mês-início
    df_pmc = df_pmc.reindex(full_idx)
    df_pmc.index.name = "Date"

    cols_num = df_pmc.select_dtypes(include=["float64","int64"]).columns
    df_pmc[cols_num] = df_pmc[cols_num].shift(2)

    return df_pmc.reset_index()

"""
Caso queira baixar os dados, descomente abaixo:
"""
#df_pmc = get_pmc_mensal()
#df_pmc.to_csv("PMC.csv")

#df_pimpf = get_pimpf_geral()
#df_pimpf.to_csv("pimpf_geral.csv")