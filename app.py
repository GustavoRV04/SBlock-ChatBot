import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pypdf import PdfReader
import os

# --- IMPORTAÇÕES DO GOOGLE GEMINI ---
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# --- CONFIGURAÇÃO DA CHAVE ---
GOOGLE_API_KEY = "Sua_chave_aqui"


# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(page_title="SBlock AI", page_icon="🛡️", layout="wide")

# --- FUNÇÕES AUXILIARES ---
@st.cache_resource
def load_ml_model():
    """Carrega o modelo de Machine Learning treinado"""
    try:
        model = joblib.load('sblock_model.pkl')
        le_estado = joblib.load('encoder_estado.pkl')
        le_target = joblib.load('encoder_target.pkl')
        return model, le_estado, le_target
    except:
        return None, None, None

@st.cache_data
def load_data():
    """Carrega dados para o dashboard"""
    try:
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, 'sblock_vendas.csv')
        if not os.path.exists(file_path):
            return pd.DataFrame()
        
        df = pd.read_csv(file_path, sep=';', encoding='utf-8')
        cols_numericas = ['total_vendas', 'total_leads', 'cac_app', 'cac_site']
        for col in cols_numericas:
            if col in df.columns and df[col].dtype == 'object':
                df[col] = df[col].str.replace(',', '.').astype(float)
        return df
    except:
        return pd.DataFrame()

def get_pdf_text(pdf_path):
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text
    except:
        return ""

# --- INTERFACE ---
st.title("🛡️ SBlock Intelligence")
st.markdown("Solução integrada de IA com Google Gemini")

# Navegação
tab1, tab2, tab3 = st.tabs(["💬 Assistente IA", "🔮 Simulador de Risco", "📊 Dashboard Executivo"])

# --- ABA 1: CHATBOT COM GEMINI ---
with tab1:
    st.header("Assistente Técnico (Powered by Gemini)")
    
    # Verificação Inicial do Arquivo
    import os
    if not os.path.exists("Manual Técnico de Dados - SBlock.pdf"):
        st.error("❌ ERRO CRÍTICO: O arquivo 'Manual Técnico de Dados - SBlock.pdf' não foi encontrado nesta pasta.")
        st.info("Por favor, coloque o PDF na mesma pasta do arquivo app.py e recarregue a página.")
    
    else:
        # Processamento do PDF
        if 'vectorstore' not in st.session_state:
            with st.spinner("Processando PDF pela primeira vez..."):
                try:
                    pdf_text = get_pdf_text("Manual Técnico de Dados - SBlock.pdf")
                    if pdf_text:
                        text_splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200)
                        chunks = text_splitter.split_text(pdf_text)
                        
                        # Criação do Banco Vetorial
                        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=GOOGLE_API_KEY)
                        st.session_state.vectorstore = FAISS.from_texts(chunks, embeddings)
                        st.success("✅ Base de conhecimento carregada com sucesso!")
                    else:
                        st.warning("⚠️ O PDF foi encontrado, mas parece estar vazio ou não contém texto extraível.")
                except Exception as e:
                    st.error(f"❌ Erro ao criar a inteligência do Chat: {e}")
                    st.write("Dica: Verifique se sua API Key do Google é válida.")

        # Interface de Pergunta
        user_question = st.text_input("Faça uma pergunta sobre o seguro:")
        
        if user_question:
            if 'vectorstore' not in st.session_state:
                st.error("⚠️ O sistema não conseguiu ler o PDF, por isso não pode responder.")
            else:
                # Lógica de Resposta
                try:
                    retriever = st.session_state.vectorstore.as_retriever()
                    llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=GOOGLE_API_KEY,
                    temperature=0.2, # Deixa a IA mais precisa e menos "criativa" para dados técnicos
                    convert_system_message_to_human=True # Ajuda a evitar erros de compatibilidade
                    )
                    
                    template = """Você é um assistente da seguradora SBlock. Responda com base no contexto abaixo:
                    Contexto: {context}
                    Pergunta: {question}
                    """
                    prompt = ChatPromptTemplate.from_template(template)
                    
                    def format_docs(docs):
                        return "\n\n".join([d.page_content for d in docs])
                    
                    chain = (
                        {"context": retriever | format_docs, "question": RunnablePassthrough()}
                        | prompt
                        | llm
                        | StrOutputParser()
                    )
                    
                    with st.spinner("Gemini analisando..."):
                        response = chain.invoke(user_question)
                        st.write(response)
                        
                except Exception as e:
                    st.error(f"❌ Erro ao gerar resposta: {e}")
# --- ABA 2: SIMULADOR  ---
with tab2:
    st.header("Simulador de Risco")
    model, le_estado, le_target = load_ml_model()
    
    if model:
        col1, col2, col3 = st.columns(3)
        with col1:
            idade = st.number_input("Idade", 18, 90, 30)
            renda = st.number_input("Renda", 1000.0, 50000.0, 5000.0)
        with col2:
            estado = st.selectbox("Estado", le_estado.classes_)
            score = st.slider("Score", 1.0, 5.0, 3.0)
        with col3:
            deps = st.checkbox("Dependentes?")
            
        if st.button("Calcular"):
            est_cod = le_estado.transform([estado])[0]
            dep_cod = 1 if deps else 0
            res = model.predict([[idade, renda, est_cod, score, dep_cod]])[0]
            st.success(f"Recomendação: {le_target.inverse_transform([res])[0]}")

# --- ABA 3: DASHBOARD ---
with tab3:
    st.header("Dashboard")
    df = load_data()
    if not df.empty:
        st.metric("Total Vendas", f"R$ {df['total_vendas'].sum():,.2f}")
        st.plotly_chart(px.bar(df, x='mes', y=['vendas_app', 'vendas_site']), use_container_width=True)
    else:
        st.warning("Dados não carregados.")