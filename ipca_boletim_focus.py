from bcb import Expectativas
import pandas as pd
import datetime

#Esse documento vai ser usado para baixar as expectativas de inflação do mês vigente no Boletim Focus do BCB
#É importante notarmos que estamos pegando a última previsão feita para o mês, que portanto acaba sendo feito no mês seguinte

#O lançamento do IPCA de verdade acontece DEPOIS do mês vigente da previsão
#Ou seja, o lançamento do IPCA de agosto acontece no início do mês de setembro

#As previsões são feitas até o lançamento do IPCA de verdade, portanto aqui eu vou...
#... pegar todas as previsões para o mês passado (últimas previsões feitas), pegar o valor mais recente data onde a previsão é feita
#(já que isso mostra a previsão mais recente para o mês) e remover todos os valores que não correspondem à essa data (última previsão feita para o mês)

em = Expectativas()
ep = em.get_endpoint('ExpectativaMercadoMensais')

#Função que puxa a expectativa de inflação do mês vigente no Boletim Focus do BCB
def get_ipca_ultima_expectativa_mensal():

    #Baixar dados
    df = (
        ep.query()
        .filter(ep.Indicador == 'IPCA')
        .filter(ep.Data >= '2005-01-01')
        .select(ep.Data, ep.DataReferencia, ep.Media, ep.Mediana, ep.DesvioPadrao)
        .filter(ep.baseCalculo == 0) #se refere a base mensal
        .orderby(ep.Data.desc())
        .collect()
    )

    df['Data'] = pd.to_datetime(df['Data']) #data de quando a previsão feita é liberada
    df['DataReferencia'] = pd.to_datetime(df['DataReferencia'], format="%m/%Y") #data cuja inflação está sendo prevista
    
    # Converter colunas numéricas para float
    df['Media'] = pd.to_numeric(df['Media'], errors='coerce')
    df['Mediana'] = pd.to_numeric(df['Mediana'], errors='coerce')
    df['DesvioPadrao'] = pd.to_numeric(df['DesvioPadrao'], errors='coerce')
    
    # Filtra apenas onde o mês da DataReferencia é anterior ou igual ao mês da Data
    df_filtrado = df[df['DataReferencia'].dt.year <= df['Data'].dt.year].copy()


    #ordenando por data de referencia e data
    df_filtrado = df_filtrado.sort_values(['DataReferencia', 'Data'], ascending=[True, False])
    
    #pegando a última previsão feita (primeira data de cada mês), já que a data referencia é o mês seguinte à data...
    #... e as previsões são feitas até o lançamento do IPCA de verdade (que acontece alguns dias depois do mês vigente)
    #portanto a última previsão é feita no mês seguinte à data referência
    #ou seja, a previsão para o mês de agosto vai alguns dias a frente no mês de setembro
    
    df_final = df_filtrado.drop_duplicates(subset='Data', keep='first').reset_index(drop=True)

    #agora estou pegando apenas a primeira data de previsão quando a data é a mesma
    df_final = df_final.drop_duplicates(subset='DataReferencia', keep='first').reset_index(drop=True)

    df_final = df_final.drop(columns=['Data'])

    #renomeando as colunas
    df_final = df_final.rename(columns={
        'Media': 'ipca_expec_media',
        'Mediana': 'ipca_expec_mediana', 
        'DesvioPadrao': 'ipca_expec_std',
        'DataReferencia': 'Date'
    })

    return df_final

    """
    LIMITAÇÃO: PARA O MÊS ATUAL DE QUANDO A FUNÇÃO É CHAMADA, ELE NÃO É TÃO RECENTE 
    (ESTOU NO DIA 06/08/2025, MAS O DIA MAIS RECENTE DE PREVISÃO QUE PEGA É 01 /08/2025)
    
    """

#df_final = get_ipca_ultima_expectativa_mensal()
#df_final.to_csv("ipca_ultima_expectativa_mensal_2005.csv", index=False)

#df_focus_2010.to_csv("ipca_ultima_expectativa_mensal_2010.csv", index=False)

#Função que puxa a expectativa de inflação do mês vigente no Boletim Focus do BCB
def get_ipca_ultima_expectativa_mensal_ipca_livres():

    #Baixar dados
    df = (
        ep.query()
        .filter(ep.Indicador == 'IPCA Livres')
        .select(ep.Data, ep.DataReferencia, ep.Media, ep.Mediana, ep.DesvioPadrao)
        .filter(ep.baseCalculo == 0) #se refere a base mensal
        .orderby(ep.Data.desc())
        .collect()
    )

    df['Data'] = pd.to_datetime(df['Data']) #data de quando a previsão feita é liberada
    df['DataReferencia'] = pd.to_datetime(df['DataReferencia'], format="%m/%Y") #data cuja inflação está sendo prevista
    
    # Converter colunas numéricas para float
    df['Media'] = pd.to_numeric(df['Media'], errors='coerce')
    df['Mediana'] = pd.to_numeric(df['Mediana'], errors='coerce')
    df['DesvioPadrao'] = pd.to_numeric(df['DesvioPadrao'], errors='coerce')
    
    # Filtra apenas onde o mês da DataReferencia é anterior ou igual ao mês da Data
    df_filtrado = df[df['DataReferencia'].dt.year <= df['Data'].dt.year].copy()


    #ordenando por data de referencia e data
    df_filtrado = df_filtrado.sort_values(['DataReferencia', 'Data'], ascending=[True, False])
    
    #pegando a última previsão feita (primeira data de cada mês), já que a data referencia é o mês seguinte à data...
    #... e as previsões são feitas até o lançamento do IPCA de verdade (que acontece alguns dias depois do mês vigente)
    #portanto a última previsão é feita no mês seguinte à data referência
    #ou seja, a previsão para o mês de agosto vai alguns dias a frente no mês de setembro
    
    df_final = df_filtrado.drop_duplicates(subset='Data', keep='first').reset_index(drop=True)

    #agora estou pegando apenas a primeira data de previsão quando a data é a mesma
    df_final = df_final.drop_duplicates(subset='DataReferencia', keep='first').reset_index(drop=True)

    df_final = df_final.drop(columns=['Data'])

    #renomeando as colunas
    df_final = df_final.rename(columns={
        'Media': 'ipca_expec_media',
        'Mediana': 'ipca_expec_mediana', 
        'DesvioPadrao': 'ipca_expec_std',
        'DataReferencia': 'Date'
    })

    return df_final

    """
    LIMITAÇÃO: PARA O MÊS ATUAL DE QUANDO A FUNÇÃO É CHAMADA, ELE NÃO É TÃO RECENTE 
    (ESTOU NO DIA 06/08/2025, MAS O DIA MAIS RECENTE DE PREVISÃO QUE PEGA É 01 /08/2025)
    
    """""

df_focus_livres = get_ipca_ultima_expectativa_mensal_ipca_livres()
#df_focus_livres.to_csv("ipca_ultima_expectativa_mensal_ipca_livres.csv", index=False)

#number of rows
print(len(df_focus_livres))