import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Definição do cabeçalho do dataset NSL-KDD
columns = [
    'duration',
    'protocol_type',
    'service',
    'flag',
    'src_bytes',
    'dst_bytes',
    'land',
    'wrong_fragment',
    'urgent',
    'hot',
    'num_failed_logins',
    'logged_in',
    'num_compromised',
    'root_shell',
    'su_attempted',
    'num_root',
    'num_file_creations',
    'num_shells',
    'num_access_files',
    'num_outbound_cmds',
    'is_host_login',
    'is_guest_login',
    'count',
    'srv_count',
    'serror_rate',
    'srv_serror_rate',
    'rerror_rate',
    'srv_rerror_rate',
    'same_srv_rate',
    'diff_srv_rate',
    'srv_diff_host_rate',
    'dst_host_count',
    'dst_host_srv_count',
    'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate',
    'dst_host_srv_serror_rate',
    'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate',
    'label',
    'difficulty_level',
]

print('Lendo o arquivo de dados...')
# Certifique-se de ter baixado o arquivo KDDTrain+.txt na mesma pasta
df = pd.read_csv('KDDTrain+.txt', names=columns)

# 2. Simplificando os rótulos: 'normal' vira 0, qualquer ataque vira 1
df['target'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)

# 3. Tratando colunas de texto (categóricas) usando LabelEncoder
le_protocol = LabelEncoder()
le_service = LabelEncoder()
le_flag = LabelEncoder()

df['protocol_type'] = le_protocol.fit_transform(df['protocol_type'])
df['service'] = le_service.fit_transform(df['service'])
df['flag'] = le_flag.fit_transform(df['flag'])

# 4. Seleção das colunas principais (Features) para o modelo de teste
features = [
    'duration',
    'protocol_type',
    'service',
    'src_bytes',
    'dst_bytes',
    'num_failed_logins',
    'logged_in',
    'count',
    'serror_rate',
]

X = df[features]
y = df['target']

# 5. Divisão em Treino (80%) e Teste (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Treinamento da Inteligência Artificial (Random Forest)
print('Treinando o modelo de Machine Learning...')
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Avaliação rápida da precisão
predictions = model.predict(X_test)
acc = accuracy_score(y_test, predictions)
print(f'Acurácia do Modelo: {acc * 100:.2f}%')

# 8. Salvando o modelo treinado e os codificadores em um arquivo
with open('modelo_seguranca.pkl', 'wb') as f:
  pickle.dump(
      {
          'model': model,
          'features': features,
          'le_protocol': le_protocol,
          'le_service': le_service,
      },
      f,
  )

print("Modelo salvo com sucesso em 'modelo_seguranca.pkl'!")