import pickle
import numpy as np
import streamlit as st

# Configuração da página do Streamlit
st.set_page_config(
    page_title="Cultura Digital Segura - Diagnóstico de IA", layout="wide"
)

# Título Principal e Subtítulo (para a extensão)
st.title("🛡️ Diagnóstico de Segurança da Rede por IA")
st.subheader(
    "Ferramenta de identificação de anomalias e intrusões para"
    " microempreendedores (MEIs)"
)

# Carregando o modelo previamente treinado e os codificadores
@st.cache_resource
def load_ml_model():
  try:
    with open("modelo_seguranca.pkl", "rb") as f:
      saved_data = pickle.load(f)
    return saved_data
  except FileNotFoundError:
    return None

saved_data = load_ml_model()

if saved_data is None:
  st.error(
    "O arquivo 'modelo_seguranca.pkl' não foi encontrado. Execute o script de"
    " treinamento primeiro!"
  )
  st.stop()

# Recuperando os componentes salvos
model = saved_data["model"]
le_protocol = saved_data["le_protocol"]
le_service = saved_data["le_service"]

st.write("---")
st.write("### Simulação de Tráfego de Rede em Tempo Real")
st.markdown(
    "Preencha os campos abaixo com as informações da conexão de rede para que a"
    " IA faça o diagnóstico."
)

# Formulário interativo para entrada de dados de uma conexão
col1, col2, col3 = st.columns(3)

with col1:
  # Pegamos as classes originais (texto) que a IA aprendeu
  protocol_options = le_protocol.classes_
  service_options = le_service.classes_

  protocol = st.selectbox("1. Tipo de Protocolo", protocol_options)
  service = st.selectbox("2. Serviço de Destino", service_options)
  duration = st.number_input(
      "3. Duração da Conexão (segundos)", min_value=0, value=0
  )

with col2:
  src_bytes = st.number_input(
      "4. Bytes Enviados (Origem)", min_value=0, value=100
  )
  dst_bytes = st.number_input(
      "5. Bytes Recebidos (Destino)", min_value=0, value=200
  )
  num_failed = st.number_input(
      "6. Tentativas de Login Falhas", min_value=0, value=0
  )

with col3:
  logged_in = st.radio(
      "7. Usuário Autenticado?",
      [1, 0],
      format_func=lambda x: "Sim" if x == 1 else "Não",
  )
  count = st.number_input(
      "8. Conexões no mesmo Host (últimos 2s)", min_value=0, value=5
  )
  serror_rate = st.slider("9. Taxa de Erros de SYN (0.0 a 1.0)", 0.0, 1.0, 0.0)

# Botão para disparar a análise da IA
st.write("---")
if st.button("🔍 ANALISAR CONEXÃO COM IA"):
  # Tratar as seleções de texto para valores numéricos usando o encoder que salvamos
  protocol_num = le_protocol.transform([protocol])[0]
  service_num = le_service.transform([service])[0]

  # Montar o vetor de entrada com os dados informados, na ordem exata do treino
  # features = ['duration', 'protocol_type', 'service', 'src_bytes', 'dst_bytes',
  #             'num_failed_logins', 'logged_in', 'count', 'serror_rate']
  input_data = np.array([[
      duration,
      protocol_num,
      service_num,
      src_bytes,
      dst_bytes,
      num_failed,
      logged_in,
      count,
      serror_rate,
  ]])

  # Predição (0 para normal, 1 para ataque) e Probabilidades
  prediction = model.predict(input_data)[0]
  probability = model.predict_proba(input_data)[0]

  st.write("### Resultado do Diagnóstico da IA:")

  if prediction == 0:
    st.success(
        f"✅ **TRÁFEGO NORMAL DETECTADO**"
        f" (Nível de Confiança da IA: {probability[0] * 100:.1f}%)"
    )
    st.info(
        "A conexão analisada apresenta padrões normais de operação de rede para"
        " este ambiente."
    )
  else:
    st.error(
        f"⚠️ **ALERTA DE SEGURANÇA: ATIVIDADE SUSPEITA DETECTADA!**"
        f" (Nível de Confiança da IA: {probability[1] * 100:.1f}%)"
    )
    st.warning(
        "**Recomendação para o Microempreendedor:** Esta conexão apresentou"
        " padrões comportamentais semelhantes a ataques de rede conhecidos (ex:"
        " Negação de Serviço, Força Bruta ou Varredura). Verifique a segurança"
        " do dispositivo de origem."
    )