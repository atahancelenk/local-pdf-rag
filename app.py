import streamlit as st
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from index_store import (
    ALL_COLLECTIONS,
    DEFAULT_COLLECTION,
    INDEX_ROOT,
    create_collection,
    delete_collection,
    index_pdf,
    list_indexes,
    list_collections,
    load_indexes,
    rename_collection,
    search_indexes,
    set_collection,
)

MODEL_LABELS = {
    "qwen2.5:3b": "qwen2.5:3b (8 GB RAM önerilir · dengeli)",
    "llama3.2:3b": "llama3.2:3b (8 GB RAM önerilir · hafif)",
    "qwen2.5:7b": "qwen2.5:7b (16 GB RAM önerilir · daha ayrıntılı)",
}

st.set_page_config(page_title="Local PDF RAG", page_icon="📄", layout="wide")
st.title("📄 Local PDF Asistanı (Ücretsiz & Çevrimdışı)")
st.caption("PDF dosyalarınız bilgisayarınızdan dışarı çıkmaz. Ollama ile tamamen lokal çalışır.")

# Oturum durumlarını (session state) başlat
if "indexes" not in st.session_state:
    st.session_state.indexes = {}
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "loaded_embedding_model" not in st.session_state:
    st.session_state.loaded_embedding_model = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

# Yan Menü: Model Ayarları ve PDF Yükleme
with st.sidebar:
    st.header("⚙️ Ayarlar")
    llm_model = st.selectbox(
        "Dil Modeli (LLM)",
        options=list(MODEL_LABELS),
        index=0,
        format_func=lambda model: MODEL_LABELS[model],
        help="RAM değerleri yaklaşık sistem önerileridir; kesin sınır değildir. Ollama, embedding modeli ve diğer uygulamalar da bellek kullanır."
    )
    embed_model = st.text_input("Embedding Modeli", value="bge-m3")
    k_results = st.slider("Referans Alınacak Parça Sayısı", min_value=2, max_value=8, value=4)

    if st.session_state.loaded_embedding_model != embed_model:
        try:
            embeddings = OllamaEmbeddings(model=embed_model)
            st.session_state.indexes, st.session_state.indexed_files = load_indexes(embed_model, embeddings)
            st.session_state.embeddings = embeddings
            st.session_state.loaded_embedding_model = embed_model
            st.session_state.messages = []
        except Exception as e:
            st.session_state.indexes = {}
            st.error(f"Kaydedilmiş indeksler açılamadı: {e}")

    st.caption(f"Kaydedilmiş PDF: {len(st.session_state.indexed_files)}")
    if st.session_state.indexed_files:
        with st.expander("Kaydedilmiş dosyalar"):
            for item in st.session_state.indexed_files:
                st.text(f"{item['source']} ({item['collection']})")

    available_collections = list_collections(embed_model)
    selected_collection = st.selectbox("Soru için koleksiyon", options=[ALL_COLLECTIONS, *available_collections])

    st.subheader("Koleksiyonlar")
    create_tab, edit_tab = st.tabs(["Oluştur", "Düzenle / Sil"])
    with create_tab:
        new_name = st.text_input("Yeni koleksiyon adı")
        if st.button("Koleksiyon Oluştur"):
            try:
                create_collection(embed_model, new_name)
                st.rerun()
            except Exception as e:
                st.error(f"Koleksiyon oluşturulamadı: {e}")
    with edit_tab:
        editable_collections = [name for name in available_collections if name != DEFAULT_COLLECTION]
        if editable_collections:
            edit_name = st.selectbox("Düzenlenecek koleksiyon", options=editable_collections)
            renamed = st.text_input("Yeni ad", value=edit_name, key=f"rename_{edit_name}")
            if st.button("Adı Değiştir"):
                try:
                    rename_collection(embed_model, edit_name, renamed)
                    st.session_state.indexed_files = list_indexes(embed_model)
                    st.rerun()
                except Exception as e:
                    st.error(f"Ad değiştirilemedi: {e}")
            if st.button("Koleksiyonu Sil", help="PDF indeksleri silinmez; bu koleksiyondaki PDF'ler Genel'e taşınır."):
                try:
                    moved = delete_collection(embed_model, edit_name)
                    st.session_state.indexed_files = list_indexes(embed_model)
                    st.success(f"Koleksiyon silindi. {moved} PDF Genel'e taşındı.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Koleksiyon silinemedi: {e}")
        else:
            st.caption("Düzenlenecek koleksiyon yok.")

        if st.session_state.indexed_files:
            st.divider()
            move_id = st.selectbox(
                "Taşınacak PDF",
                options=[item["id"] for item in st.session_state.indexed_files],
                format_func=lambda index_id: next(item["source"] for item in st.session_state.indexed_files if item["id"] == index_id),
            )
            current_file = next(item for item in st.session_state.indexed_files if item["id"] == move_id)
            st.caption(f"Şu an: {current_file['collection']}")
            move_to = st.selectbox("Hedef koleksiyon", options=available_collections)
            if st.button("PDF'yi Taşı"):
                try:
                    set_collection(embed_model, move_id, move_to)
                    st.session_state.indexed_files = list_indexes(embed_model)
                    st.rerun()
                except Exception as e:
                    st.error(f"PDF taşınamadı: {e}")

    st.divider()
    st.header("📂 PDF Yükle")
    upload_collection = st.selectbox(
        "Yüklenecek PDF'lerin koleksiyonu",
        options=available_collections,
        help="Yeni koleksiyonlar yukarıdaki Oluştur sekmesinden eklenir. Tümü yalnızca soru araması içindir.",
    )
    uploaded_files = st.file_uploader(
        "Bir veya birden fazla PDF seçin",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("PDF'leri İşle ve İndeksle", type="primary", disabled=not uploaded_files):
        file_progress = st.progress(0, text="İndeksleme başlıyor...")
        created = 0
        skipped = 0
        failed = False
        embeddings = OllamaEmbeddings(model=embed_model)
        for file_number, uploaded_file in enumerate(uploaded_files, start=1):
            def show_progress(page, total):
                file_progress.progress(
                    (file_number - 1 + page / max(total, 1)) / len(uploaded_files),
                    text=f"{uploaded_file.name}: {page}/{total} sayfa",
                )

            try:
                was_created, chunks = index_pdf(
                    uploaded_file.getvalue(), uploaded_file.name, embed_model, embeddings, show_progress, upload_collection
                )
                created += int(was_created)
                skipped += int(not was_created)
                file_progress.progress(file_number / len(uploaded_files), text=f"{uploaded_file.name}: {chunks} parça kaydedildi")
            except Exception as e:
                st.error(f"{uploaded_file.name} işlenemedi: {e}\n\nOllama çalışıyor mu ve embedding modeli indirilmiş mi kontrol edin.")
                failed = True
                break
        try:
            st.session_state.indexes, st.session_state.indexed_files = load_indexes(embed_model, embeddings)
            st.session_state.embeddings = embeddings
            st.session_state.messages = []
        except Exception as e:
            st.error(f"Kaydedilmiş indeksler açılamadı: {e}")
        if created or skipped:
            st.success(f"{created} PDF kaydedildi, {skipped} PDF zaten kayıtlıydı. İndeksler {INDEX_ROOT} klasöründe tutuluyor.")
        if failed:
            st.info("Tamamlanan PDF'ler kaydedildi. Sorunu çözdükten sonra aynı dosyaları tekrar seçebilirsiniz; kayıtlı olanlar atlanır.")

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
    if not st.session_state.indexes:
        st.warning("Önce sol menüden PDF yükleyip 'PDF'leri İşle ve İndeksle' butonuna tıklayın.")
    elif selected_collection != ALL_COLLECTIONS and not any(item["collection"] == selected_collection for item in st.session_state.indexed_files):
        st.warning("Bu koleksiyonda henüz PDF yok. Başka bir koleksiyon seçin veya PDF yükleyin.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            # 1. Retrieval: En alakalı parçaları getir
            retrieved_docs = search_indexes(
                st.session_state.indexes,
                st.session_state.indexed_files,
                st.session_state.embeddings,
                selected_collection,
                prompt,
                k_results,
            )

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
