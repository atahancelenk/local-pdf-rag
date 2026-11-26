import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="Local PDF RAG", page_icon="📄", layout="wide")
st.title("📄 Local PDF Asistanı (Ücretsiz & Çevrimdışı)")
st.caption("PDF dosyalarınız bilgisayarınızdan dışarı çıkmaz. Ollama ile tamamen lokal çalışır.")

# Oturum durumlarını (session state) başlat
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Yan Menü: Model Ayarları ve PDF Yükleme
with st.sidebar:
    st.header("⚙️ Ayarlar")
    llm_model = st.selectbox(
        "Dil Modeli (LLM)",
        options=["qwen2.5:3b", "llama3.2:3b", "qwen2.5:7b"],
        index=0,
        help="Bilgisayarınızın RAM kapasitesine göre model seçin."
    )
    embed_model = st.text_input("Embedding Modeli", value="bge-m3")
    k_results = st.slider("Referans Alınacak Parça Sayısı", min_value=2, max_value=8, value=4)

    st.divider()
    st.header("📂 PDF Yükle")
    uploaded_files = st.file_uploader(
        "Bir veya birden fazla PDF seçin",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("PDF'leri İşle ve İndeksle", type="primary", disabled=not uploaded_files):
        with st.spinner("PDF'ler okunuyor ve vektör veritabanı oluşturuluyor..."):
            try:
                all_docs = []
                for uploaded_file in uploaded_files:
                    # PyMuPDFLoader dosya yolu istediği için geçici dosya oluşturuyoruz
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    loader = PyMuPDFLoader(tmp_path)
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata["source"] = uploaded_file.name
                    all_docs.extend(docs)
                    os.remove(tmp_path)

                if not all_docs:
                    st.error("PDF'lerden metin okunamadı. Taranmış (görsel) bir PDF olabilir.")
                else:
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=150
                    )
                    chunks = splitter.split_documents(all_docs)

                    embeddings = OllamaEmbeddings(model=embed_model)
                    st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
                    st.session_state.messages = []
                    st.success(f"Tamamlandı! {len(uploaded_files)} PDF, {len(chunks)} parçaya bölündü.")
            except Exception as e:
                st.error(f"Hata oluştu: {e}\n\nOllama'nın arka planda çalıştığından ve modellerin indirildiğinden emin olun.")

    if st.button("Sohbeti Temizle"):
        st.session_state.messages = []
        st.rerun()

# Önceki sohbet mesajlarını ekranda göster
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Kullanılan Kaynaklar"):
                for src in msg["sources"]:
                    st.markdown(src)

# Kullanıcıdan soru al
if prompt := st.chat_input("Yüklediğiniz PDF'ler hakkında bir soru sorun..."):
    if st.session_state.vectorstore is None:
        st.warning("Önce sol menüden PDF yükleyip 'PDF'leri İşle ve İndeksle' butonuna tıklayın.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            # 1. Retrieval: En alakalı parçaları getir
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": k_results})
            retrieved_docs = retriever.invoke(prompt)

            context_text = "\n\n---\n\n".join(
                f"[Kaynak: {d.metadata.get('source', 'Bilinmiyor')}, Sayfa {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
                for d in retrieved_docs
            )

            # 2. Prompt hazırlığı
            rag_prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "Sen yalnızca verilen PDF bağlamına dayanarak cevap veren yardımcı bir asistansın. "
                    "Cevabın bağlamda yoksa uydurma, 'Yüklenen belgelerde bu bilgiye rastlanmadı.' de. "
                    "Cevabı kullanıcının sorduğu dilde, net ve anlaşılır şekilde yaz."
                ),
                (
                    "human",
                    "Bağlam:\n{context}\n\nSoru: {question}"
                )
            ])

            llm = ChatOllama(model=llm_model, temperature=0.1)
            messages = rag_prompt.format_messages(context=context_text, question=prompt)

            # 3. Generation: Cevabı akış (stream) halinde yazdır
            def stream_response():
                for chunk in llm.stream(messages):
                    yield chunk.content

            full_response = st.write_stream(stream_response())

            # Kaynakları derle
            sources_list = []
            for d in retrieved_docs:
                file_name = d.metadata.get("source", "Bilinmiyor")
                page_num = d.metadata.get("page", 0) + 1
                snippet = d.page_content[:200].replace("\n", " ") + "..."
                sources_list.append(f"- **{file_name} (Sayfa {page_num}):** {snippet}")

            with st.expander("📚 Kullanılan Kaynaklar"):
                for src in sources_list:
                    st.markdown(src)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": sources_list
            })