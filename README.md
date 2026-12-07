# Chatbot Conversacional com Self-Consistency

Aplicação de chat desenvolvida em **Python**, **Streamlit** e **Google Gemini**, como projeto final da disciplina **Arquitetura Transformer e Grandes Modelos de Linguagem (LLMs)**, ministrada pelo **Professor Rogério**, no Curso de Especialização em Inteligência Artificial Generativa Aplicada.

- **Repositório:** https://github.com/Aleborsa/Chatbot.git
- **Vídeo demonstrativo (YouTube):** `[adicione o link do vídeo aqui]`

O projeto implementa a estratégia de raciocínio **Autoconsistência (Self-Consistency)**. Em vez de solicitar uma única resposta ao modelo, a aplicação gera múltiplos caminhos de resolução de forma independente e, em seguida, utiliza uma etapa de agregação para identificar os caminhos que sustentam a resposta selecionada.

## Funcionalidades

- Interface conversacional com os componentes nativos `st.chat_message` e `st.chat_input`.
- Histórico de mensagens mantido em `st.session_state`, permitindo perguntas subsequentes que dependam do contexto da conversa.
- Integração com a API do Gemini por meio da biblioteca `google-genai`.
- Geração paralela de **3 a 5 caminhos de raciocínio**, com quantidade configurável na barra lateral.
- Temperatura de amostragem configurável para controlar a diversidade entre os caminhos.
- Agregação dos caminhos pelo Gemini, com identificação dos índices dos caminhos vencedores.
- Cálculo das métricas de consenso em Python: quantidade de caminhos concordantes e divergentes, caminhos vencedores e classificação do consenso.
- Exibição dos detalhes da votação e dos caminhos em uma área expansível, sem ocupar permanentemente a interface principal do chat.
- Indicador de processamento com `st.spinner`.
- Tratamento de erros de configuração, validação do agregador e respostas da API.
- Botão para limpar o histórico e reiniciar a conversa.

## Tecnologias utilizadas

- **Python 3.10 ou superior**
- **Streamlit** — interface web e gerenciamento da sessão.
- **Google GenAI SDK (`google-genai`)** — integração com o Gemini.
- **Pydantic** — definição e validação das estruturas de dados retornadas pelo modelo.
- **python-dotenv** — carregamento da chave de API a partir do arquivo `.env`.

## Pré-requisitos

Antes de executar a aplicação, é necessário ter:

1. Python 3.10 ou superior instalado.
2. Uma chave de API do Google Gemini.
3. Os arquivos `app.py` e `requirements.txt` na pasta do projeto.

## Instalação

1. Clone o repositório e acesse a pasta do projeto:

```bash
git clone https://github.com/Aleborsa/Chatbot.git
cd Chatbot
```

2. (Opcional, mas recomendado) Crie e ative um ambiente virtual:

```bash
python -m venv .venv
```

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux/macOS:**
  ```bash
  source .venv/bin/activate
  ```

3. Instale as dependências listadas no `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Configuração da chave de API

A aplicação busca a chave de autenticação na variável de ambiente `GEMINI_API_KEY`. Para facilitar a configuração local, o projeto utiliza `python-dotenv` e carrega essa variável de um arquivo chamado `.env`.

Crie um arquivo `.env` na mesma pasta de `app.py` e adicione:

```env
GEMINI_API_KEY=sua_chave_de_api
```

Substitua `sua_chave_de_api` pela chave válida da sua conta Google AI Studio.

> **Segurança:** não compartilhe sua chave de API e não envie o arquivo `.env` para repositórios públicos. Recomenda-se adicionar `.env` ao `.gitignore`.

Exemplo de `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.pyc
```

## Como executar

Na pasta que contém `app.py`, execute:

```bash
streamlit run app.py
```

O Streamlit iniciará o servidor local e disponibilizará o endereço da aplicação no terminal. Abra o endereço indicado no navegador.

## Como utilizar

1. Abra a aplicação no navegador.
2. Digite uma pergunta no campo de mensagem e envie.
3. Aguarde a geração dos caminhos e a etapa de agregação. Durante esse processo, a interface apresenta um indicador de carregamento.
4. Consulte a resposta consolidada no chat.
5. Para visualizar os detalhes da estratégia, abra a seção **Detalhes do raciocínio** exibida abaixo da resposta. Ela apresenta as métricas de consenso e os caminhos considerados vencedores ou divergentes.
6. Envie novas perguntas para continuar a conversa utilizando o histórico da sessão.
7. Para começar uma nova conversa, utilize **Reiniciar conversa** na barra lateral.

A barra lateral também permite ajustar o modelo Gemini, a quantidade de caminhos gerados e a temperatura de amostragem.

## Como funciona a estratégia Self-Consistency

A estratégia implementada está organizada em duas etapas principais:

### 1. Geração independente dos caminhos

A função `executar_autoconsistencia()` prepara o histórico da conversa e a pergunta atual. Em seguida, utiliza `ThreadPoolExecutor` para executar em paralelo várias chamadas ao Gemini, conforme a quantidade configurada na interface.

Cada chamada gera um objeto estruturado com os passos de resolução e uma conclusão curta, utilizando o schema Pydantic `CaminhoRaciocinio`. A temperatura configurada é aplicada às chamadas de amostragem para permitir diversidade entre as respostas.

### 2. Agregação e cálculo do consenso

Após a geração dos caminhos, a função `agregar_por_consenso()` envia os passos de raciocínio e as conclusões ao Gemini para comparação e seleção dos caminhos que sustentam a resposta escolhida. O resultado é estruturado pelo schema `ResultadoConsenso`.

Na sequência, `consolidar_metricas_votacao()` valida o retorno do agregador e calcula as métricas em Python. Os índices dos caminhos vencedores são conferidos em relação à quantidade de caminhos gerados; os demais são classificados como divergentes. O consenso é apresentado como **Unânime**, **Maioria** ou **Divergente**, conforme a quantidade de caminhos vencedores.

**Observação:** a identificação dos caminhos vencedores é feita pelo modelo na etapa de agregação. A contagem, a classificação e a validação dos índices são realizadas deterministicamente pelo código Python.

## Organização do código

O arquivo `app.py` concentra a aplicação e está dividido em três partes principais:

| Parte | Responsabilidade |
|---|---|
| Schemas estruturados | Define os formatos `CaminhoRaciocinio`, `ResultadoConsenso` e a exceção `ErroValidacaoAgregador`. |
| Integração com Gemini e Self-Consistency | Inicializa o cliente, prepara o histórico, gera os caminhos, agrega os resultados e calcula as métricas. |
| Interface Streamlit | Renderiza o chat, apresenta os detalhes do reasoning, recebe mensagens e permite reiniciar a conversa. |

## Tratamento de erros

A aplicação apresenta mensagens específicas para algumas falhas comuns:

- **Chave ausente ou configuração inválida:** verifique se `GEMINI_API_KEY` está definida corretamente no arquivo `.env`.
- **Erro 401 ou 403:** confira se a chave de API é válida e se possui acesso ao serviço.
- **Erro 404:** confira o nome do modelo selecionado na barra lateral e se ele está disponível para sua chave/projeto.
- **Erro 429:** a API sinalizou limite de requisições. Aguarde antes de tentar novamente ou reduza a quantidade de caminhos na barra lateral.
- **Resposta vazia ou retorno inválido do agregador:** verifique a resposta da API e os dados retornados pela etapa de agregação.

O modelo padrão configurado no código é `gemini-3.1-flash-lite`. O nome do modelo pode ser ajustado na barra lateral.

## Observações sobre o uso da API

Cada pergunta exige múltiplas chamadas ao Gemini: uma chamada para cada caminho de amostragem e uma chamada adicional para a agregação. Portanto, com **N caminhos**, são realizadas **N + 1 chamadas** por turno.

A execução paralela reduz a espera entre as chamadas de amostragem, mas o tempo total também depende da disponibilidade e do tempo de resposta da API.