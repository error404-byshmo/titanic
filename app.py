import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

modelo = joblib.load("modelo_titanic.pkl")

st.title("Voce sobreviveria no titanic?")

st.sidebar.header("Faça suas escolhas")
classe = st.sidebar.selectbox(label="Qual a sua classe?", options=[1, 2, 3])
st.info("Classe 1 = Econômica, Classe 2 = Premium, Classe 3 = Executiva")
sexo = st.sidebar.radio("Sexo", ["Masculino", "Feminino"])
sexo = 0 if sexo == "Masculino" else 1
idade = st.sidebar.slider("Idade", 1, 80, 30)
irmão = st.sidebar.slider("Número de irmão/cônjuge a bordo", 0, 5, 0)
pais_filhos = st.sidebar.slider("Número de pais/filhos a bordo", 0, 5, 0)
preço_passagem = st.sidebar.slider("Preço pago em U$", 0.0, 600.0, 50.0)

dados_usuário = pd.DataFrame(
    {
        "Classe": [classe],
        "Sexo": [sexo],
        "Idade": [idade],
        "Irmãos_Conjuges": [irmão],
        "Pais_Filhos": [pais_filhos],
        "Preço_Passagem": [preço_passagem],
    }
)

st.subheader("Seus dados")
st.write(dados_usuário)

if st.button("Vou sobreviver!?"):
    previsao = modelo.predict(dados_usuário)[0]
    probabilidades = modelo.predict_proba(dados_usuário)[0]
    st.subheader("Resultado da previsão")
    if previsao == 1:
        st.success("🎉 você viveria!")
    else:
        st.error("💀 foi de base!")

    st.subheader("Probabilidade de sobreviver")
    fig, ax = plt.subplots()
    ax.bar(["Não Sobrevive", "Sobrevive"], probabilidades)
    ax.set_ylabel("Probabilidade")
    ax.set_ylim(0, 1)
    st.pyplot(fig)
