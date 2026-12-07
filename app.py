import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

# Carrega variáveis do arquivo .env (GEMINI_API_KEY)
load_dotenv()

MODELO_PADRAO = "gemini-3.1-flash-lite"


# =============================================================================
# 1. SCHEMAS ESTRUTURADOS (PYDANTIC) PARA O BACK-END DE REASONING
# =============================================================================
class CaminhoRaciocinio(BaseModel):
    """Representa um caminho independente de raciocínio gerado na amostragem."""

    passos_raciocinio: list[str] = Field(
        description="Lista ordenada com as etapas lógicas usadas para resolver a questão."
    )
    conclusao_curta: str = Field(
        description="Resumo direto da resposta/conclusão alcançada por este caminho."
    )


class ResultadoConsenso(BaseModel):
    """Representa o julgamento estruturado da etapa de agregação / votação majoritária."""

    caminhos_vencedores: list[int] = Field(
        description="Números (de 1 a N) dos caminhos que chegaram à conclusão escolhida."
    )
    resumo_votacao: str = Field(
        description="Explicação objetiva de como os caminhos concordaram ou divergiram e por que a conclusão final venceu."
    )
    resposta_final: str = Field(
        description="Resposta final completa, clara e bem formatada para ser entregue ao usuário."
    )


class ErroValidacaoAgregador(Exception):
    """Lançada quando o agregador retorna índices inválidos ou resposta vazia."""


# =============================================================================
# 2. CAMADA DE INTEGRAÇÃO COM O GEMINI E ESTRATÉGIA DE SELF-CONSISTENCY
# =============================================================================
def criar_cliente_gemini() -> genai.Client:
    """Inicializa o cliente google-genai lendo a chave da variável de ambiente."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Variável de ambiente GEMINI_API_KEY não encontrada. "
            "Verifique seu arquivo .env ou configure a chave no sistema."
        )
    return genai.Client(api_key=api_key)


def _extrair_schema(response: Any, schema_cls: type[BaseModel]) -> Any:
    """Extrai o objeto Pydantic validado a partir da resposta da API."""
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        return parsed
    if not getattr(response, "text", None):
        raise RuntimeError("O modelo retornou uma resposta vazia.")
    return schema_cls.model_validate_json(response.text)


def montar_historico_contents(
        mensagens: list[dict[str, Any]], prompt_atual: str
) -> list[types.Content]:
    """
    Converte o histórico limpo do Streamlit para o formato nativo Content da API,
    preservando apenas turnos oficiais (sem poluir o contexto com rascunhos intermediários).
    """
    contents: list[types.Content] = []
    for msg in mensagens:
        role_api = "user" if msg["role"] == "user" else "model"
        contents.append(
            types.Content(
                role=role_api,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_atual)],
        )
    )
    return contents


def gerar_caminho_individual(
        client: genai.Client,
        model_name: str,
        historico_contents: list[types.Content],
        temperatura: float,
        indice: int,
) -> CaminhoRaciocinio:
    """Executa uma amostra independente de raciocínio passo a passo."""
    instrucao_amostragem = (
        "Você é um assistente analítico rigoroso. Resolva a última mensagem do usuário "
        "considerando o histórico da conversa. Pense passo a passo, verifique cálculos, "
        "premissas e possíveis pegadinhas lógicas antes de formular sua conclusão curta. "
        f"(Amostra independente #{indice + 1})"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=historico_contents,
        config=types.GenerateContentConfig(
            system_instruction=instrucao_amostragem,
            temperature=temperatura,
            response_mime_type="application/json",
            response_schema=CaminhoRaciocinio,
        ),
    )
    return _extrair_schema(response, CaminhoRaciocinio)


def agregar_por_consenso(
        client: genai.Client,
        model_name: str,
        historico_anterior: list[types.Content],
        prompt_atual: str,
        caminhos: list[CaminhoRaciocinio],
) -> ResultadoConsenso:
    """
    Etapa de agregação da Autoconsistência: analisa os N caminhos gerados,
    identifica o consenso por votação majoritária e sintetiza a resposta final.
    """
    blocos_caminhos = []
    for idx, caminho in enumerate(caminhos, start=1):
        passos_fmt = "\n".join(f"  - {passo}" for passo in caminho.passos_raciocinio)
        blocos_caminhos.append(
            f"### Caminho {idx}\n"
            f"Passos:\n{passos_fmt}\n"
            f"Conclusão proposta: {caminho.conclusao_curta}"
        )

    prompt_agregacao = (
            "Abaixo está a pergunta atual do usuário e múltiplos caminhos de raciocínio "
            "gerados de forma independente pela técnica de Self-Consistency.\n\n"
            f"PERGUNTA ATUAL DO USUÁRIO:\n{prompt_atual}\n\n"
            "CAMINHOS GERADOS:\n"
            + "\n\n".join(blocos_caminhos)
            + "\n\nINSTRUÇÕES DE AGREGAÇÃO:\n"
              "1. Compare as conclusões e verifique a coerência lógica de cada caminho.\n"
              "2. Eleja a resposta com maior consenso (votação majoritária); em caso de empate "
              "ou erro óbvio na maioria, priorize o raciocínio logicamente correto e justifique.\n"
              "3. Redija uma resposta final clara, natural e direta ao usuário em português, "
              "sem expor jargões internos da votação no campo 'resposta_final'.\n"
              "4. Preencha 'caminhos_vencedores' apenas com os números inteiros únicos "
              "(de 1 a N, sem repetição) dos caminhos cuja conclusão coincide com a resposta eleita."
    )

    contents_agregacao = [
        *historico_anterior,
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_agregacao)],
        ),
    ]

    response = client.models.generate_content(
        model=model_name,
        contents=contents_agregacao,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Você é o módulo agregador de uma arquitetura Self-Consistency. "
                "Seja objetivo na avaliação do consenso e didático na resposta final."
            ),
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=ResultadoConsenso,
        ),
    )
    return _extrair_schema(response, ResultadoConsenso)


def executar_autoconsistencia(
        client: genai.Client,
        model_name: str,
        mensagens_historico: list[dict[str, Any]],
        prompt_atual: str,
        num_caminhos: int = 3,
        temperatura: float = 0.7,
) -> tuple[ResultadoConsenso, list[CaminhoRaciocinio]]:
    """
    Orquestra o pipeline completo de Self-Consistency:
    1) Dispara N caminhos de raciocínio em paralelo com temperatura controlada.
    2) Agrega os caminhos via votação majoritária/consenso para gerar a resposta final.
    """
    historico_completo = montar_historico_contents(mensagens_historico, prompt_atual)
    historico_anterior = historico_completo[:-1]

    # Etapa 1: Amostragem paralela de múltiplos caminhos de raciocínio
    with ThreadPoolExecutor(max_workers=num_caminhos) as executor:
        futures = [
            executor.submit(
                gerar_caminho_individual,
                client,
                model_name,
                historico_completo,
                temperatura,
                i,
            )
            for i in range(num_caminhos)
        ]
        caminhos = [future.result() for future in futures]

    # Etapa 2: Agregação e eleição da resposta com maior consenso
    consenso = agregar_por_consenso(
        client=client,
        model_name=model_name,
        historico_anterior=historico_anterior,
        prompt_atual=prompt_atual,
        caminhos=caminhos,
    )
    return consenso, caminhos


def consolidar_metricas_votacao(
        consenso: ResultadoConsenso, caminhos: list[CaminhoRaciocinio]
) -> dict[str, Any]:
    """Valida o retorno do agregador e calcula contagens de forma determinística."""
    total = len(caminhos)

    if total == 0:
        raise ErroValidacaoAgregador("Nenhum caminho de raciocínio foi gerado.")

    if len(consenso.caminhos_vencedores) != len(set(consenso.caminhos_vencedores)):
        raise ErroValidacaoAgregador("O agregador retornou índices duplicados.")

    if not consenso.resposta_final.strip():
        raise ErroValidacaoAgregador("O agregador retornou uma resposta final vazia.")

    indices_invalidos = [
        i for i in consenso.caminhos_vencedores if not (1 <= i <= total)
    ]
    vencedores = sorted({i for i in consenso.caminhos_vencedores if 1 <= i <= total})

    if not vencedores or indices_invalidos:
        raise ErroValidacaoAgregador(
            f"Retorno inválido para caminhos_vencedores: {consenso.caminhos_vencedores} "
            f"(esperado índices entre 1 e {total})."
        )

    divergentes = [i for i in range(1, total + 1) if i not in vencedores]
    qtd_concordantes = len(vencedores)
    qtd_divergentes = len(divergentes)

    if qtd_concordantes == total:
        nivel = f"Unânime ({qtd_concordantes}/{total})"
    elif qtd_concordantes > total / 2:
        nivel = f"Maioria ({qtd_concordantes}/{total})"
    else:
        nivel = f"Divergente ({qtd_concordantes}/{total})"

    return {
        "nivel_consenso": nivel,
        "qtd_concordantes": qtd_concordantes,
        "qtd_divergentes": qtd_divergentes,
        "caminhos_vencedores": vencedores,
        "caminhos_divergentes": divergentes,
        "resumo_votacao": consenso.resumo_votacao,
        "caminhos": [c.model_dump() for c in caminhos],
    }


# =============================================================================
# 3. INTERFACE CONVERSACIONAL EM STREAMLIT
# =============================================================================
def renderizar_detalhes_reasoning(detalhes: dict[str, Any]) -> None:
    """Exibe métricas explícitas da votação e os caminhos em bloco recolhido."""
    with st.expander(f"Detalhes do raciocínio — {detalhes['nivel_consenso']}"):
        col1, col2, col3 = st.columns(3)
        col1.metric("Concordantes", detalhes["qtd_concordantes"])
        col2.metric("Divergentes", detalhes["qtd_divergentes"])
        vencedores_fmt = (
                ", ".join(f"#{i}" for i in detalhes["caminhos_vencedores"]) or "Nenhum"
        )
        col3.metric("Caminhos vencedores", vencedores_fmt)

        st.markdown(f"**Resumo da votação:** {detalhes['resumo_votacao']}")
        st.divider()

        caminhos: list[dict[str, Any]] = detalhes["caminhos"]
        vencedores_set = set(detalhes["caminhos_vencedores"])
        rotulos_abas = [
            f"Caminho {i} (Vencedor)" if i in vencedores_set else f"Caminho {i} (Divergente)"
            for i in range(1, len(caminhos) + 1)
        ]

        abas = st.tabs(rotulos_abas)
        for aba, caminho in zip(abas, caminhos):
            with aba:
                for passo in caminho["passos_raciocinio"]:
                    st.markdown(f"- {passo}")
                st.info(f"**Conclusão proposta:** {caminho['conclusao_curta']}")


def main() -> None:
    st.set_page_config(
        page_title="Chatbot com Self-Consistency",
        page_icon="🧠",
        layout="centered",
    )

    # Inicialização do estado visual e de contexto da sessão
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Barra lateral: parâmetros da estratégia e reset de contexto
    with st.sidebar:
        st.header("Configurações de Reasoning")
        st.caption("Estratégia ativa: **Autoconsistência (Self-Consistency)**")

        model_name = st.text_input(
            "Modelo Gemini",
            value=MODELO_PADRAO,
            help="Caso receba erro 404 na sua conta, tente 'gemini-3.1-flash-lite-preview' ou 'gemini-2.5-flash'.",
        ).strip()

        num_caminhos = st.slider(
            "Caminhos de raciocínio (N)",
            min_value=3,
            max_value=5,
            value=3,
            step=1,
            help="Quantidade de raciocínios independentes gerados em paralelo antes da votação.",
        )

        temperatura = st.slider(
            "Temperatura de amostragem",
            min_value=0.3,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Controla a diversidade entre os caminhos de raciocínio gerados.",
        )

        st.divider()
        if st.button("Reiniciar conversa", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.rerun()

    st.title("Chatbot com Self-Consistency")
    st.caption(
        "Cada pergunta dispara múltiplos caminhos de raciocínio em paralelo no Gemini "
        "e elege a resposta final por consenso."
    )

    # Renderiza histórico da sessão
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("detalhes_reasoning"):
                renderizar_detalhes_reasoning(msg["detalhes_reasoning"])

    # Entrada de nova mensagem do usuário
    if prompt := st.chat_input("Digite sua pergunta..."):
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                client = criar_cliente_gemini()
                with st.spinner(
                        f"Executando {num_caminhos} caminhos de raciocínio em paralelo e avaliando consenso..."
                ):
                    consenso, caminhos = executar_autoconsistencia(
                        client=client,
                        model_name=model_name or MODELO_PADRAO,
                        mensagens_historico=st.session_state.messages,
                        prompt_atual=prompt,
                        num_caminhos=num_caminhos,
                        temperatura=temperatura,
                    )

                detalhes = consolidar_metricas_votacao(consenso, caminhos)

                st.markdown(consenso.resposta_final)
                renderizar_detalhes_reasoning(detalhes)

                # Só grava o turno no histórico após sucesso para não corromper o contexto
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": consenso.resposta_final,
                        "detalhes_reasoning": detalhes,
                    }
                )


            except ValueError as err:
                st.error(f"Erro de configuração: {err}")
            except ErroValidacaoAgregador as err:

                st.error(f"Erro na validação do consenso: {err}")
            except errors.APIError as err:
                if err.code == 429:
                    st.error(
                        "Limite de requisições da API atingido (429). "
                        "Aguarde alguns segundos ou reduza o número de caminhos na barra lateral."
                    )
                elif err.code == 404:
                    st.error(
                        f"Modelo '{model_name}' não encontrado (404). "
                        "Ajuste o nome do modelo na barra lateral."
                    )
                elif err.code in (401, 403):
                    st.error(
                        "Falha de autenticação na API do Gemini (401/403). "
                        "Verifique se sua GEMINI_API_KEY no arquivo .env está correta."
                    )
                else:
                    st.error(f"Erro na API do Gemini ({err.code}): {err.message}")
            except Exception as err:
                st.error(f"Erro inesperado durante o processamento: {err}")


if __name__ == "__main__":
    main()
