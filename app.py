import requests
import json
import PyPDF2
import pdfplumber
import chardet
import streamlit as st
from datetime import datetime
import hashlib
import base64
import tempfile
from pathlib import Path
import concurrent.futures
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re
import os
import certifi
import ssl
import urllib.request
import logging



# import streamlit as st
import pandas as pd
# import numpy as np
from transformers import pipeline
# import time
import requests
from functools import wraps

# 设置页面配置，这应该是脚本中第一个Streamlit命令
st.set_page_config(
    page_title="高速Streamlit应用",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 优化1: 缓存数据加载函数
@st.cache_data(ttl=3600, show_spinner="正在加载数据...")  # ttl设置缓存有效期（秒）
def load_large_dataset(file_path):
    """
    模拟加载大型数据集，使用cache_data避免重复读取。
    """
    # 模拟耗时操作
    time.sleep(3)
    data = pd.DataFrame({
        'id': range(1000),
        'feature_1': np.random.randn(1000),
        'feature_2': np.random.randn(1000)
    })
    return data

# 优化2: 缓存机器学习模型（不可变资源）
@st.cache_resource(show_spinner="正在加载语义模型...")  # 使用cache_resource
def load_ml_model(model_name="distilbert-base-uncased-finetuned-sst-2-english"):
    """
    加载机器学习模型。使用cache_resource确保模型只加载一次，
    并在多个用户会话间共享（如果部署在多线程/进程中，需注意配置）。
    """
    try:
        # 例如，加载一个文本分类模型
        classifier = pipeline("sentiment-analysis", model=model_name)
        return classifier
    except Exception as e:
        st.error(f"高级语义模型加载失败: {e}。将使用轻量级规则匹配。")
        return None

# 优化3: 昂贵的计算函数也进行缓存
@st.cache_data(show_spinner="正在执行计算...")
def expensive_computation(dataframe, factor):
    time.sleep(2)  # 模拟复杂计算
    result = dataframe['feature_1'] * factor
    return resul





# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 修复SSL证书问题的多种方案
def fix_ssl_issues():
    """多方案解决SSL证书问题"""
    try:
        # 方案1: 使用certifi的证书
        os.environ['SSL_CERT_FILE'] = certifi.where()
        os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
        
        # 方案2: 禁用SSL验证（不推荐，但作为备选）
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        # 方案3: 创建自定义SSL上下文
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        
    except Exception as e:
        logger.warning(f"SSL配置过程中出现警告: {e}")

# 应用SSL修复
fix_ssl_issues()

# 页面配置
st.set_page_config(
    page_title="灵析 - 多文档论文分析助手", 
    page_icon="🧠", 
    layout="wide"
)
st.markdown("""<meta charset="utf-8">""", unsafe_allow_html=True)

# 初始化会话状态
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = {}
if 'current_file_hash' not in st.session_state:
    st.session_state.current_file_hash = ""
if 'current_files_hashes' not in st.session_state:
    st.session_state.current_files_hashes = []
if 'processing_stats' not in st.session_state:
    st.session_state.processing_stats = {"total_processed": 0, "avg_time": 0.0}
if 'sentence_model' not in st.session_state:
    st.session_state.sentence_model = None
if 'document_embeddings' not in st.session_state:
    st.session_state.document_embeddings = {}
if 'use_fallback_embedding' not in st.session_state:
    st.session_state.use_fallback_embedding = False

# 改进的模型初始化函数
def init_sentence_model():
    """改进的句子嵌入模型初始化，包含降级方案"""
    if st.session_state.sentence_model is None:
        try:
            with st.spinner("正在加载语义理解模型..."):
                # 尝试加载主模型
                st.session_state.sentence_model = SentenceTransformer(
                    'paraphrase-multilingual-MiniLM-L12-v2',
                    # 添加SSL配置选项
                    ssl_verify=False
                )
                st.session_state.use_fallback_embedding = False
                return True
        except Exception as e:
            logger.error(f"主模型加载: {str(e)}")
            st.warning("高级语义模型加载，将使用轻量级文本匹配方案")
            
            # 降级到轻量级方案
            st.session_state.use_fallback_embedding = True
            st.session_state.sentence_model = None
            return True  # 降级方案仍然返回True，表示可以继续运行
    
    return True

# 轻量级文本相似度计算（降级方案）
def fallback_text_similarity(text1, text2):
    """基于TF-IDF的轻量级文本相似度计算"""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return similarity
    except Exception as e:
        # 如果TF-IDF也失败，使用简单的Jaccard相似度
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        return intersection / union if union > 0 else 0

# 缓存配置：PDF文本提取
@st.cache_data(ttl=3600, show_spinner=True)
def extract_text_from_pdf(uploaded_file) -> str:
    """使用pdfplumber更可靠地提取PDF文本"""
    full_text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"
    except Exception as e:
        try:
            uploaded_file.seek(0)
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    full_text += text + "\n"
        except Exception as e2:
            return f"PDF提取失败: {str(e2)}"
    return full_text

@st.cache_data(ttl=600, show_spinner=False)
def fast_extract_multiple_pdfs(uploaded_files):
    """快速并行提取多个PDF文本"""
    results = {}
    
    def extract_single(file):
        file_hash = hashlib.md5(file.getvalue()).hexdigest()
        text = extract_text_from_pdf(file)
        return file_hash, text, file.name
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(extract_single, file): file for file in uploaded_files}
        
        for future in concurrent.futures.as_completed(futures):
            try:
                file_hash, text, filename = future.result()
                results[file_hash] = {
                    'text': text,
                    'file_name': filename
                }
            except Exception as e:
                st.error(f"文件 {filename} 处理失败: {str(e)}")
    
    return results

def ensure_utf8(text: str) -> str:
    """确保文本使用正确的UTF-8编码"""
    if not text:
        return ""
    try:
        encoding_info = chardet.detect(text.encode('utf-8', errors='replace'))
        detected_encoding = encoding_info.get('encoding', 'utf-8')
        if detected_encoding and detected_encoding.lower() != 'utf-8':
            text = text.encode(detected_encoding, errors='replace').decode('utf-8', errors='replace')
    except:
        text = text.encode('utf-8', errors='replace').decode('utf-8', errors='replace')
    return text

def smart_context_extraction(full_text: str, max_length: int = 3000) -> str:
    """智能提取论文的核心部分作为上下文"""
    if not full_text or len(full_text.strip()) < 100:
        return "无法从PDF中提取有效文本内容"
    if len(full_text) <= max_length:
        return full_text
    
    text_lower = full_text.lower()
    start_section = full_text[:800]
    conclusion_section = ""
    
    conclusion_keywords = ['结论', '总结', 'conclusion', 'summary', '本研究', '本文']
    for keyword in conclusion_keywords:
        idx = text_lower.find(keyword.lower())
        if idx != -1 and idx > len(full_text) * 0.6:
            conclusion_start = max(0, idx - 200)
            conclusion_end = min(len(full_text), idx + 800)
            conclusion_section = full_text[conclusion_start:conclusion_end]
            break
    
    if conclusion_section:
        smart_text = start_section + "\n[...]\n" + conclusion_section
    else:
        mid_point = len(full_text) // 2
        smart_text = (full_text[:800] + "\n[...]\n" + 
                     full_text[mid_point-400:mid_point+400] + "\n[...]\n" + 
                     full_text[-800:])
    return smart_text[:max_length]

def create_literature_review_context(file_contexts: dict) -> str:
    """为多文档综述创建优化的上下文"""
    combined_context = "多文档综合分析：以下是对多篇相关论文内容的整合分析\n\n"
    
    for i, (file_hash, context_info) in enumerate(file_contexts.items(), 1):
        combined_context += f"=== 文档 {i}: {context_info['file_name']} ===\n"
        combined_context += f"核心内容：{context_info['context'][:1500]}\n\n"
    
    combined_context += """请基于以上多篇论文内容，生成一个综合性的文献综述，重点关注：
    1. 各文献的研究主题和关联性
    2. 研究方法和技术路线的异同
    3. 主要发现和结论的对比分析
    4. 研究领域的现状和发展趋势
    5. 存在的知识空白和未来研究方向"""
    
    return combined_context

def chunk_text_for_embedding(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    """将文本分块用于嵌入计算"""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    sentences = re.split(r'[。！？!?\.\n]', text)
    
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + "。"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + "。"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # 如果分块太大，强制分割
    final_chunks = []
    for chunk in chunks:
        if len(chunk) > chunk_size * 1.5:
            for i in range(0, len(chunk), chunk_size - overlap):
                final_chunks.append(chunk[i:i + chunk_size])
        else:
            final_chunks.append(chunk)
    
    return final_chunks

def build_document_embeddings(file_contexts: dict):
    """为多文档构建语义嵌入（支持降级方案）"""
    if not init_sentence_model():
        return {}
    
    embeddings_data = {}
    
    for file_hash, context_info in file_contexts.items():
        text = context_info.get('full_text', context_info['context'])
        chunks = chunk_text_for_embedding(text)
        
        if st.session_state.use_fallback_embedding:
            # 使用轻量级方案
            chunk_embeddings = []
            for i, chunk in enumerate(chunks):
                chunk_embeddings.append({
                    'text': chunk,
                    'embedding': None,  # 轻量级方案不存储嵌入向量
                    'chunk_id': i,
                    'keywords': extract_keywords(chunk)  # 提取关键词用于匹配
                })
        else:
            # 使用完整的嵌入模型
            chunk_embeddings = []
            for i, chunk in enumerate(chunks):
                embedding = st.session_state.sentence_model.encode(chunk)
                chunk_embeddings.append({
                    'text': chunk,
                    'embedding': embedding,
                    'chunk_id': i
                })
        
        embeddings_data[file_hash] = {
            'file_name': context_info['file_name'],
            'chunks': chunk_embeddings,
            'full_text': text,
            'use_fallback': st.session_state.use_fallback_embedding
        }
    
    st.session_state.document_embeddings = embeddings_data
    return embeddings_data

def extract_keywords(text: str, max_keywords: int = 10) -> list:
    """从文本中提取关键词（轻量级方案使用）"""
    # 简单的关键词提取：过滤停用词，选择重要词汇
    words = re.findall(r'[\w\u4e00-\u9fff]+', text.lower())
    
    # 简单停用词列表（可扩展）
    stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这个', '那个'}
    
    # 词频统计
    word_freq = {}
    for word in words:
        if len(word) > 1 and word not in stopwords:
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # 返回频率最高的关键词
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    return [word for word, freq in sorted_words[:max_keywords]]

def semantic_search_across_documents(question: str, top_k: int = 5) -> list:
    """跨文档语义搜索（支持降级方案）"""
    if not st.session_state.document_embeddings:
        return []
    
    if not init_sentence_model():
        return []
    
    results = []
    
    if st.session_state.use_fallback_embedding:
        # 轻量级关键词匹配方案
        question_keywords = set(extract_keywords(question))
        
        for file_hash, doc_data in st.session_state.document_embeddings.items():
            for chunk in doc_data['chunks']:
                chunk_keywords = set(chunk.get('keywords', []))
                
                # 计算关键词重叠度
                if question_keywords and chunk_keywords:
                    overlap = len(question_keywords.intersection(chunk_keywords))
                    similarity = overlap / len(question_keywords.union(chunk_keywords))
                else:
                    similarity = 0
                
                # 添加文本长度权重
                length_weight = min(len(chunk['text']) / 1000, 1.0)
                similarity *= length_weight
                
                results.append({
                    'file_hash': file_hash,
                    'file_name': doc_data['file_name'],
                    'chunk_text': chunk['text'],
                    'similarity': similarity,
                    'chunk_id': chunk['chunk_id'],
                    'method': 'keyword'
                })
    else:
        # 完整的嵌入向量相似度搜索
        question_embedding = st.session_state.sentence_model.encode(question)
        
        for file_hash, doc_data in st.session_state.document_embeddings.items():
            for chunk in doc_data['chunks']:
                similarity = cosine_similarity(
                    [question_embedding], 
                    [chunk['embedding']]
                )[0][0]
                
                results.append({
                    'file_hash': file_hash,
                    'file_name': doc_data['file_name'],
                    'chunk_text': chunk['text'],
                    'similarity': similarity,
                    'chunk_id': chunk['chunk_id'],
                    'method': 'embedding'
                })
    
    # 按相似度排序并返回前top_k个结果
    results.sort(key=lambda x: x['similarity'], reverse=True)
    return results[:top_k]

def create_cross_document_qa_context(question: str, search_results: list) -> str:
    """为跨文档问答创建上下文"""
    if not search_results:
        return "未找到相关的文档内容。"
    
    context = f"用户问题：{question}\n\n"
    context += "基于以下从多个文档中检索到的相关内容进行回答：\n\n"
    
    for i, result in enumerate(search_results, 1):
        method_indicator = "🔤" if result.get('method') == 'keyword' else "🤖"
        context += f"【文档{i}】{result['file_name']} {method_indicator} (相关度：{result['similarity']:.3f})\n"
        context += f"相关内容：{result['chunk_text'][:800]}\n\n"
    
    context += """请基于以上从多个文档中检索到的信息，给出综合性的回答：
    1. 如果信息充分，请给出全面、准确的回答
    2. 如果不同文档有矛盾或不同观点，请指出并分析
    3. 如果信息不足，请说明需要补充哪些方面的信息
    4. 引用具体文档中的具体信息来支持你的回答"""
    
    return context

@st.cache_data(ttl=600, show_spinner=False)
def improved_ask_ai(question: str, context: str, api_key: str) -> str:
    """改进的AI问答函数"""
    url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
    }
    
    optimized_prompt = f"""
    你是一个专业的科研助手。请严格基于以下论文内容回答问题。

    论文内容片段：
    {context}

    用户问题：{question}

    请确保回答：
    1. 严格基于提供的论文内容，不添加外部知识
    2. 专业术语保持原文准确表述
    3. 回答要简洁、准确、专业
    """
    
    data = {
        "model": "glm-4-air",
        "messages": [{"role": "user", "content": optimized_prompt}],
        "temperature": 0.1,
        "max_tokens": 1500
    }
    
    try:
        start_time = time.time()
        response = requests.post(
            url, 
            headers=headers, 
            data=json.dumps(data, ensure_ascii=False), 
            timeout=30
        )
        response.encoding = 'utf-8'
        response.raise_for_status()
        result = response.json()
        processing_time = time.time() - start_time
        
        # 更新处理统计
        st.session_state.processing_stats["total_processed"] += 1
        old_avg = st.session_state.processing_stats["avg_time"]
        count = st.session_state.processing_stats["total_processed"]
        new_avg = (old_avg * (count - 1) + processing_time) / count
        st.session_state.processing_stats["avg_time"] = new_avg
        
        if 'choices' in result and len(result['choices']) > 0:
            return result['choices'][0]['message']['content']
        else:
            return "AI返回结果格式异常"
    except requests.exceptions.Timeout:
        return "请求超时，请稍后重试"
    except Exception as e:
        return f"处理过程中出错: {str(e)}"

def generate_literature_review(file_contexts: dict, api_key: str) -> str:
    """生成多文档文献综述"""
    combined_context = create_literature_review_context(file_contexts)
    
    review_prompt = """请基于提供的多篇论文，撰写一个全面的文献综述。要求：

    1. **研究主题概述**：总结各文献的核心研究主题和关联性
    2. **方法对比**：分析不同文献使用的研究方法和技术路线
    3. **发现整合**：综合各文献的主要发现和结论
    4. **趋势分析**：识别研究现状和发展趋势
    5. **研究空白**：指出存在的知识空白和未来方向
    
    请以学术综述的格式组织内容，确保逻辑清晰、重点突出。"""
    
    return improved_ask_ai(review_prompt, combined_context, api_key)

def cross_document_qa(question: str, file_contexts: dict, api_key: str) -> str:
    """跨文档智能问答（改进版本）"""
    # 显示当前使用的搜索方法
    if st.session_state.use_fallback_embedding:
        st.info("🔤 使用关键词匹配模式（轻量级方案）")
    else:
        st.info("🤖 使用语义嵌入搜索（高级模式）")
    
    # 构建文档嵌入
    if not st.session_state.document_embeddings:
        with st.spinner("正在构建文档索引..."):
            build_document_embeddings(file_contexts)
    
    # 语义搜索
    with st.spinner("正在跨文档搜索相关信息..."):
        search_results = semantic_search_across_documents(question, top_k=5)
    
    # 过滤低相关度结果
    filtered_results = [r for r in search_results if r['similarity'] > 0.1]
    
    if not filtered_results:
        st.warning("⚠️ 未找到高度相关的内容，将基于文档整体内容进行回答")
        # 使用所有文档的摘要内容作为备选
        fallback_context = "基于以下文档的整体内容回答问题：\n\n"
        for file_hash, context_info in file_contexts.items():
            fallback_context += f"文档：{context_info['file_name']}\n"
            fallback_context += f"内容摘要：{context_info['context'][:1000]}...\n\n"
        
        qa_prompt = f"请基于提供的文档内容回答：{question}"
        answer = improved_ask_ai(qa_prompt, fallback_context, api_key)
        return answer, []
    
    # 创建问答上下文
    qa_context = create_cross_document_qa_context(question, filtered_results)
    
    # 生成回答
    qa_prompt = f"请基于提供的多文档内容回答以下问题：{question}"
    answer = improved_ask_ai(qa_prompt, qa_context, api_key)
    
    return answer, filtered_results

def save_uploaded_file(uploaded_file) -> str:
    """保存上传的文件到会话状态，返回文件哈希值"""
    file_content = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_content).hexdigest()
    
    if file_hash not in st.session_state.uploaded_files:
        st.session_state.uploaded_files[file_hash] = {
            'file_name': uploaded_file.name,
            'file_content': file_content,
            'upload_time': datetime.now(),
            'file_size': len(file_content)
        }
    
    return file_hash

def add_to_conversation_history(question: str, answer: str, tab_type: str, file_hash: str):
    """添加对话记录到历史中，关联文件哈希"""
    conversation_item = {
        "timestamp": datetime.now(),
        "question": question,
        "answer": answer,
        "tab_type": tab_type,
        "file_hash": file_hash
    }
    st.session_state.conversation_history.append(conversation_item)
    
    if len(st.session_state.conversation_history) > 100:
        st.session_state.conversation_history = st.session_state.conversation_history[-100:]

def add_multi_file_conversation(question: str, answer: str, tab_type: str, file_hashes: list, search_results: list = None):
    """添加多文件对话记录到历史中"""
    conversation_item = {
        "timestamp": datetime.now(),
        "question": question,
        "answer": answer,
        "tab_type": tab_type,
        "file_hashes": file_hashes,
        "is_multi_file": True,
        "search_results": search_results
    }
    st.session_state.conversation_history.append(conversation_item)
    
    if len(st.session_state.conversation_history) > 100:
        st.session_state.conversation_history = st.session_state.conversation_history[-100:]

def get_file_info_by_hash(file_hash: str) -> dict:
    """根据文件哈希获取文件信息"""
    if file_hash in st.session_state.uploaded_files:
        return st.session_state.uploaded_files[file_hash]
    return None

def clear_conversation_history():
    """清空对话历史"""
    st.session_state.conversation_history = []
    st.session_state.uploaded_files = {}
    st.session_state.current_files_hashes = []
    st.session_state.document_embeddings = {}
    st.success("对话历史和文件缓存已清空！")

def export_conversation_history():
    """导出对话历史为文本文件，包含文件关联信息"""
    if not st.session_state.conversation_history:
        return None
    
    history_text = "灵析 - 论文对话记录（含多文档功能）\n"
    history_text += f"导出时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
    history_text += f"处理统计: 总计{st.session_state.processing_stats['total_processed']}次查询，平均耗时{st.session_state.processing_stats['avg_time']:.1f}秒\n"
    history_text += "="*60 + "\n\n"
    
    files_conversations = {}
    multi_file_conversations = []
    
    for item in st.session_state.conversation_history:
        if item.get('is_multi_file', False):
            multi_file_conversations.append(item)
        else:
            file_hash = item['file_hash']
            if file_hash not in files_conversations:
                files_conversations[file_hash] = []
            files_conversations[file_hash].append(item)
    
    for file_hash, conversations in files_conversations.items():
        file_info = get_file_info_by_hash(file_hash)
        if file_info:
            history_text += f"文件: {file_info['file_name']}\n"
            history_text += f"上传时间: {file_info['upload_time'].strftime('%Y-%m-%d %H:%M')}\n"
            history_text += f"文件大小: {file_info['file_size']} bytes\n"
            history_text += "-"*50 + "\n"
            
            for i, item in enumerate(conversations, 1):
                history_text += f"  对话 {i} ({item['tab_type']}):\n"
                history_text += f"  时间: {item['timestamp'].strftime('%H:%M')}\n"
                history_text += f"  问题: {item['question']}\n"
                history_text += f"  回答: {item['answer']}\n"
                history_text += "  " + "-"*30 + "\n"
            history_text += "\n"
    
    if multi_file_conversations:
        history_text += "多文档综合分析记录:\n"
        history_text += "="*50 + "\n"
        
        for i, item in enumerate(multi_file_conversations, 1):
            history_text += f"综合分析 {i} ({item['tab_type']}):\n"
            history_text += f"时间: {item['timestamp'].strftime('%H:%M')}\n"
            history_text += f"涉及文件数: {len(item['file_hashes'])}\n"
            
            for j, f_hash in enumerate(item['file_hashes'], 1):
                f_info = get_file_info_by_hash(f_hash)
                if f_info:
                    history_text += f"  文件{j}: {f_info['file_name']}\n"
            
            if item.get('search_results'):
                history_text += f"语义搜索结果: {len(item['search_results'])}个相关片段\n"
            
            history_text += f"问题: {item['question']}\n"
            history_text += f"回答: {item['answer']}\n"
            history_text += "-"*40 + "\n\n"
    
    return history_text

# 界面设置
st.title("🧠 灵析 - 多文档论文分析助手")
st.write("上传单篇或多篇论文PDF，快速获取摘要、深度问答和综合性文献综述！")

# SSL状态显示
if st.session_state.use_fallback_embedding:
    st.warning("🔤 当前使用轻量级关键词匹配模式（高级语义搜索不可用）")
else:
    st.success("🤖 高级语义搜索模式已启用")

# 文件上传
uploaded_files = st.file_uploader(
    "选择论文PDF文件", 
    type="pdf", 
    accept_multiple_files=True,
    help="支持单文件上传进行深度分析，或多文件上传生成综合性文献综述"
)

api_key = st.text_input("请输入你的智谱AI API Key", type="password")

# 侧边栏
with st.sidebar:
    st.header("📊 系统状态")
    
    if st.session_state.processing_stats["total_processed"] > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("总处理次数", st.session_state.processing_stats["total_processed"])
        with col2:
            st.metric("平均耗时", f"{st.session_state.processing_stats['avg_time']:.1f}秒")
    
    st.header("📚 文件与历史记录")
    
    if st.session_state.uploaded_files:
        st.subheader("已上传的文件")
        files_list = list(st.session_state.uploaded_files.items())[-8:]
        
        for file_hash, file_info in files_list:
            is_current = file_hash in st.session_state.current_files_hashes or file_hash == st.session_state.current_file_hash
            
            with st.expander(f"📄 {file_info['file_name']} {'✅' if is_current else ''}"):
                st.write(f"大小: {file_info['file_size']:,} bytes")
                st.write(f"上传: {file_info['upload_time'].strftime('%m-%d %H:%M')}")
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("设为当前", key=f"set_{file_hash}", use_container_width=True):
                        st.session_state.current_file_hash = file_hash
                        st.session_state.current_files_hashes = [file_hash]
                        st.rerun()
                
                with col2:
                    if st.button("删除", key=f"del_{file_hash}", use_container_width=True, type="secondary"):
                        if file_hash in st.session_state.uploaded_files:
                            del st.session_state.uploaded_files[file_hash]
                        st.session_state.conversation_history = [
                            item for item in st.session_state.conversation_history 
                            if item.get('file_hash') != file_hash and 
                            (not item.get('file_hashes') or file_hash not in item.get('file_hashes', []))
                        ]
                        st.rerun()
    
    st.subheader("💬 对话历史")
    single_file_count = len([item for item in st.session_state.conversation_history if not item.get('is_multi_file', False)])
    multi_file_count = len([item for item in st.session_state.conversation_history if item.get('is_multi_file', False)])
    
    st.write(f"**单文档分析:** {single_file_count}条")
    st.write(f"**多文档综述:** {multi_file_count}条")
    st.write(f"**文件数量:** {len(st.session_state.uploaded_files)}个")
    
    if st.session_state.document_embeddings:
        search_mode = "关键词匹配" if st.session_state.use_fallback_embedding else "语义搜索"
        st.success(f"✅ 文档索引已构建 ({search_mode})")
        total_chunks = sum(len(doc['chunks']) for doc in st.session_state.document_embeddings.values())
        st.write(f"**索引分块:** {total_chunks}个")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("清空历史", type="secondary", use_container_width=True):
            clear_conversation_history()
            st.rerun()
    with col2:
        if st.session_state.conversation_history:
            history_text = export_conversation_history()
            st.download_button(
                label="导出记录",
                data=history_text,
                file_name=f"论文分析记录_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True
            )

# 修复选项卡索引计算逻辑
def get_tab_indices(uploaded_files_count):
    if uploaded_files_count <= 1:
        return {
            "api_test": 0,
            "summary": 1,
            "qa": 2,
            "inspiration": 3,
            "history": 4,
            "file_management": 5,
            "total_tabs": 6
        }
    else:
        return {
            "api_test": 0,
            "cross_doc_qa": 1,
            "literature_review": 2,
            "history": 3,
            "file_management": 4,
            "total_tabs": 5
        }

# 根据上传文件数量创建正确的选项卡
uploaded_files_count = len(uploaded_files) if uploaded_files else 0
tab_indices = get_tab_indices(uploaded_files_count)

# 创建选项卡
if uploaded_files_count <= 1:
    tab_names = ["🧪 API测试", "📄 智能摘要", "❓ 深度问答", "💡 创新启发", "📋 完整历史", "📁 文件管理"]
    tabs = st.tabs(tab_names[:tab_indices["total_tabs"]])
else:
    tab_names = ["🧪 API测试", "🔍 跨文档智能问答", "📊 多文档综述", "📋 完整历史", "📁 文件管理"]
    tabs = st.tabs(tab_names[:tab_indices["total_tabs"]])

# API测试选项卡
with tabs[tab_indices["api_test"]]:
    st.subheader("API连接测试")
    if st.button("测试API连通性"):
        if api_key:
            with st.spinner("测试中..."):
                test_prompt = "请回复'连接正常'确认API工作状态。"
                test_result = improved_ask_ai(test_prompt, "测试文本", api_key)
                st.write("测试结果：", test_result)
                if "连接正常" in test_result:
                    st.success("✅ API连接正常！")
                else:
                    st.error("❌ API连接异常")
        else:
            st.error("请先输入API Key")

# 单文件处理逻辑
current_file_hashes = []
file_contexts = {}

if uploaded_files and api_key:
    if len(uploaded_files) == 1:
        # 单文件处理模式
        st.success("📄 单文件上传成功！")
        uploaded_file = uploaded_files[0]
        current_file_hash = save_uploaded_file(uploaded_file)
        current_file_info = get_file_info_by_hash(current_file_hash)
        
        if st.session_state.current_file_hash != current_file_hash:
            with st.spinner("正在解析PDF内容..."):
                raw_text = extract_text_from_pdf(uploaded_file)
                
                if not raw_text or len(raw_text.strip()) < 50:
                    st.error("无法从PDF中提取有效文本")
                    st.stop()
                
                processed_text = ensure_utf8(raw_text)
                context = smart_context_extraction(processed_text, 3000)
                
                st.session_state.processed_text = processed_text
                st.session_state.context = context
                st.session_state.current_file_hash = current_file_hash
                st.session_state.current_files_hashes = [current_file_hash]
                
                with st.expander("🔍 文件信息和文本预览"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**文件名:** {current_file_info['file_name']}")
                        st.write(f"**文件大小:** {current_file_info['file_size']:,} bytes")
                        st.write(f"**上传时间:** {current_file_info['upload_time'].strftime('%Y-%m-%d %H:%M')}")
                    
                    with col2:
                        st.text_area("文本预览", context[:500] + "..." if len(context) > 500 else context, 
                                   height=200, key="text_preview")
        
        # 单文件分析选项卡
        if uploaded_files_count <= 1 and "summary" in tab_indices:
            with tabs[tab_indices["summary"]]:
                st.subheader("论文核心摘要")
                if st.button("生成智能摘要", key="summary_btn"):
                    start_time = time.time()
                    with st.spinner("正在分析论文内容..."):
                        summary_prompt = """请用一段话准确概括这篇论文的以下方面：
                        1. 研究背景和问题
                        2. 核心方法或技术路线  
                        3. 主要发现或结论
                        4. 研究意义或创新点
                        """
                        summary = improved_ask_ai(summary_prompt, st.session_state.context, api_key)
                        processing_time = time.time() - start_time
                        
                        add_to_conversation_history(
                            question=summary_prompt,
                            answer=summary,
                            tab_type="智能摘要",
                            file_hash=current_file_hash
                        )
                        
                        st.success(f"摘要生成完成（耗时：{processing_time:.1f}秒）")
                        st.write(summary)
        
        if uploaded_files_count <= 1 and "qa" in tab_indices:
            with tabs[tab_indices["qa"]]:
                st.subheader("向论文提问")
                user_question = st.text_input("输入你的问题", key="user_question")
                
                if st.button("获取答案", key="qa_btn") and user_question:
                    start_time = time.time()
                    with st.spinner("正在分析问题..."):
                        answer = improved_ask_ai(user_question, st.session_state.context, api_key)
                        processing_time = time.time() - start_time
                        
                        add_to_conversation_history(
                            question=user_question,
                            answer=answer,
                            tab_type="深度问答",
                            file_hash=current_file_hash
                        )
                        
                        st.success(f"回答生成完成（耗时：{processing_time:.1f}秒）")
                        st.write("**助手回答：**", answer)
        
        if uploaded_files_count <= 1 and "inspiration" in tab_indices:
            with tabs[tab_indices["inspiration"]]:
                st.subheader("灵感火花")
                if st.button("生成创新启发", key="inspire_btn"):
                    start_time = time.time()
                    with st.spinner("正在激发创新思维..."):
                        inspiration_prompt = """基于这篇论文的内容，请：
                        1. 提出两个可能的新研究方向
                        2. 建议一个跨学科结合的创新点子
                        3. 指出研究的局限性或未来工作方向
                        """
                        inspiration = improved_ask_ai(inspiration_prompt, st.session_state.context, api_key)
                        processing_time = time.time() - start_time
                        
                        add_to_conversation_history(
                            question=inspiration_prompt,
                            answer=inspiration,
                            tab_type="创新启发",
                            file_hash=current_file_hash
                        )
                        
                        st.success(f"启发生成完成（耗时：{processing_time:.1f}秒）")
                        st.write(inspiration)
    
    else:
        # 多文件处理模式
        st.success(f"📚 多文件上传成功！共 {len(uploaded_files)} 个文件")
        
        current_file_hashes = []
        for uploaded_file in uploaded_files:
            file_hash = save_uploaded_file(uploaded_file)
            current_file_hashes.append(file_hash)
        
        st.session_state.current_files_hashes = current_file_hashes
        
        # 跨文档智能问答选项卡
        if "cross_doc_qa" in tab_indices:
            with tabs[tab_indices["cross_doc_qa"]]:
                st.subheader("🔍 跨文档智能问答")
                st.write("向多个文档提出综合性问题，系统将从所有文档中智能检索相关信息进行回答")
                
                col1, col2 = st.columns([3, 1])
                with col1:
                    cross_doc_question = st.text_input(
                        "输入跨文档问题",
                        placeholder="例如：比较各文献使用的研究方法有何异同？这些研究的主要发现有哪些共同点？",
                        key="cross_doc_question"
                    )
                
                with col2:
                    st.write("")
                    st.write("")
                    search_depth = st.selectbox("搜索深度", ["标准", "深度"], key="search_depth")
                
                st.write("**示例问题:**")
                example_cols = st.columns(3)
                example_questions = [
                    "各文献的研究方法对比",
                    "这些研究的主要结论有哪些一致性",
                    "不同文献中的技术路线差异"
                ]
                
                for i, (col, example) in enumerate(zip(example_cols, example_questions)):
                    with col:
                        if st.button(example, key=f"example_{i}", use_container_width=True):
                            cross_doc_question = example
                            st.rerun()
                
                if st.button("🚀 开始跨文档搜索", type="primary", disabled=not cross_doc_question):
                    if not api_key:
                        st.error("请输入API Key")
                        st.stop()
                    
                    current_file_hashes = []
                    file_contexts = {}
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # 步骤1: 提取文本
                    status_text.text("步骤1/4: 正在提取多文档文本内容...")
                    extraction_results = fast_extract_multiple_pdfs(uploaded_files)
                    progress_bar.progress(25)
                    
                    # 步骤2: 处理上下文
                    status_text.text("步骤2/4: 正在处理文档上下文...")
                    for i, (file_hash, file_data) in enumerate(extraction_results.items()):
                        if file_data['text'] and len(file_data['text'].strip()) > 100:
                            processed_text = ensure_utf8(file_data['text'])
                            context = smart_context_extraction(processed_text, 2500)
                            file_contexts[file_hash] = {
                                'file_name': file_data['file_name'],
                                'context': context,
                                'full_text': processed_text
                            }
                            current_file_hashes.append(file_hash)
                        progress_bar.progress(25 + int(25 * (i + 1) / len(extraction_results)))
                    
                    # 步骤3: 跨文档问答
                    status_text.text("步骤3/4: 正在执行跨文档语义搜索...")
                    start_time = time.time()
                    
                    with st.spinner("AI正在分析多文档内容并生成回答..."):
                        answer, search_results = cross_document_qa(cross_doc_question, file_contexts, api_key)
                        processing_time = time.time() - start_time
                    
                    progress_bar.progress(90)
                    
                    # 步骤4: 显示结果
                    status_text.text("步骤4/4: 正在生成最终结果...")
                    
                    add_multi_file_conversation(
                        question=cross_doc_question,
                        answer=answer,
                        tab_type="跨文档智能问答",
                        file_hashes=current_file_hashes,
                        search_results=search_results
                    )
                    
                    progress_bar.progress(100)
                    status_text.text("完成！")
                    
                    st.success(f"✅ 跨文档问答完成！耗时：{processing_time:.1f}秒")
                    
                    if search_results:
                        with st.expander("🔍 语义搜索结果详情", expanded=True):
                            st.write(f"**共找到 {len(search_results)} 个相关文本片段:**")
                            
                            for i, result in enumerate(search_results, 1):
                                with st.container():
                                    method_icon = "🔤" if result.get('method') == 'keyword' else "🤖"
                                    st.markdown(f"**片段 {i}** {method_icon} - {result['file_name']} (相关度: {result['similarity']:.3f})")
                                    st.text_area(f"内容 {i}", result['chunk_text'], height=150, 
                                              key=f"result_{i}", label_visibility="collapsed")
                                    st.markdown("---")
                    
                    st.subheader("🤖 智能回答")
                    st.write(answer)
                    
                    qa_text = f"跨文档智能问答记录\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
                    qa_text += f"问题: {cross_doc_question}\n"
                    qa_text += f"涉及文档数: {len(uploaded_files)}个\n"
                    qa_text += "="*50 + "\n\n"
                    qa_text += answer
                    
                    if search_results:
                        qa_text += "\n\n语义搜索结果:\n" + "="*50 + "\n"
                        for i, result in enumerate(search_results, 1):
                            qa_text += f"\n片段{i} - {result['file_name']} (相关度: {result['similarity']:.3f})\n"
                            qa_text += f"{result['chunk_text']}\n"
                    
                    st.download_button(
                        label="📥 下载问答记录",
                        data=qa_text,
                        file_name=f"跨文档问答_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                        mime="text/plain"
                    )
                    
                    progress_bar.empty()
                    status_text.empty()
        
        # 多文档综述选项卡
        if "literature_review" in tab_indices:
            with tabs[tab_indices["literature_review"]]:
                st.subheader("📊 多文档文献综述")
                st.write(f"已选择 {len(uploaded_files)} 个文件进行综合分析")
                
                with st.expander("📁 已选文件列表", expanded=True):
                    for i, uploaded_file in enumerate(uploaded_files, 1):
                        file_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
                        file_info = get_file_info_by_hash(file_hash)
                        if file_info:
                            st.write(f"{i}. **{file_info['file_name']}** ({file_info['file_size']:,} bytes)")
                
                col1, col2 = st.columns([2, 1])
                with col1:
                    review_scope = st.selectbox(
                        "综述深度",
                        ["标准综述（快速分析）", "深度综述（详细对比）", "专题综述（特定角度）"],
                        help="选择综述的详细程度和分析角度"
                    )
                
                with col2:
                    st.write("")
                    st.write("")
                
                if st.button("🚀 生成综合性文献综述", type="primary", use_container_width=True):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("步骤1/3: 正在提取多文档文本内容...")
                    with st.spinner("并行提取文本中..."):
                        extraction_results = fast_extract_multiple_pdfs(uploaded_files)
                        progress_bar.progress(30)
                    
                    status_text.text("步骤2/3: 正在处理文档上下文...")
                    file_contexts = {}
                    for i, (file_hash, file_data) in enumerate(extraction_results.items()):
                        if file_data['text'] and len(file_data['text'].strip()) > 100:
                            processed_text = ensure_utf8(file_data['text'])
                            context = smart_context_extraction(processed_text, 2000)
                            file_contexts[file_hash] = {
                                'file_name': file_data['file_name'],
                                'context': context
                            }
                        progress_bar.progress(30 + int(40 * (i + 1) / len(extraction_results)))
                    
                    status_text.text("步骤3/3: 正在生成综合性文献综述...")
                    start_time = time.time()
                    
                    with st.spinner("AI正在分析多文档内容并生成综述..."):
                        literature_review = generate_literature_review(file_contexts, api_key)
                        processing_time = time.time() - start_time
                    
                    progress_bar.progress(100)
                    status_text.text("完成！")
                    
                    add_multi_file_conversation(
                        question=f"生成{review_scope} - 基于{len(uploaded_files)}个文档",
                        answer=literature_review,
                        tab_type="多文档综述",
                        file_hashes=current_file_hashes
                    )
                    
                    st.success(f"✅ 文献综述生成完成！耗时：{processing_time:.1f}秒")
                    
                    st.subheader("📋 综合性文献综述")
                    st.write(literature_review)
                    
                    review_text = f"综合性文献综述\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
                    review_text += f"基于文档数: {len(uploaded_files)}个\n"
                    review_text += f"综述类型: {review_scope}\n"
                    review_text += "="*50 + "\n\n"
                    review_text += literature_review
                    
                    st.download_button(
                        label="📥 下载综述文档",
                        data=review_text,
                        file_name=f"文献综述_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                        mime="text/plain"
                    )
                    
                    progress_bar.empty()
                    status_text.empty()

# 完整历史选项卡
if "history" in tab_indices:
    with tabs[tab_indices["history"]]:
        st.subheader("📋 完整对话历史（按文件分组）")
        
        if st.session_state.conversation_history:
            single_file_records = []
            multi_file_records = []
            
            for item in st.session_state.conversation_history:
                if item.get('is_multi_file', False):
                    multi_file_records.append(item)
                else:
                    single_file_records.append(item)
            
            if multi_file_records:
                st.subheader("🌐 多文档分析记录")
                for item in reversed(multi_file_records):
                    with st.expander(f"📊 {item['tab_type']} - {len(item['file_hashes'])}个文档 - {item['timestamp'].strftime('%m-%d %H:%M')}", expanded=False):
                        st.write(f"**分析类型:** {item['tab_type']}")
                        st.write(f"**分析时间:** {item['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                        st.write(f"**涉及文档:**")
                        
                        for file_hash in item['file_hashes']:
                            file_info = get_file_info_by_hash(file_hash)
                            if file_info:
                                st.write(f"  • {file_info['file_name']}")
                        
                        if item.get('search_results'):
                            st.write(f"**语义搜索结果:** {len(item['search_results'])}个相关片段")
                            for i, result in enumerate(item['search_results'][:3], 1):
                                st.write(f"  片段{i}: {result['file_name']} (相关度: {result['similarity']:.3f})")
                        
                        st.write(f"**分析内容:**")
                        st.write(item['answer'])
                        st.markdown("---")
            
            if single_file_records:
                st.subheader("📄 单文档分析记录")
                files_conversations = {}
                for item in single_file_records:
                    file_hash = item['file_hash']
                    if file_hash not in files_conversations:
                        files_conversations[file_hash] = []
                    files_conversations[file_hash].append(item)
                
                for file_hash, conversations in files_conversations.items():
                    file_info = get_file_info_by_hash(file_hash)
                    if file_info:
                        with st.expander(f"📄 {file_info['file_name']} ({len(conversations)}条记录)", expanded=False):
                            for i, item in enumerate(reversed(conversations), 1):
                                with st.container():
                                    st.markdown(f"**记录 {i}** · {item['tab_type']} · "
                                              f"{item['timestamp'].strftime('%Y-%m-%d %H:%M')}")
                                    st.write(f"**问题:** {item['question']}")
                                    st.write(f"**回答:** {item['answer']}")
                                    st.markdown("---")
        else:
            st.info("暂无对话历史记录")

# 文件管理选项卡
if "file_management" in tab_indices:
    with tabs[tab_indices["file_management"]]:
        st.subheader("📁 文件管理")
        
        if st.session_state.uploaded_files:
            st.write(f"**已存储文件数量:** {len(st.session_state.uploaded_files)}")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                total_size = sum(f['file_size'] for f in st.session_state.uploaded_files.values())
                st.metric("总存储大小", f"{total_size:,} bytes")
            with col2:
                oldest_time = min(f['upload_time'] for f in st.session_state.uploaded_files.values())
                st.metric("最早上传", oldest_time.strftime('%m-%d'))
            with col3:
                newest_time = max(f['upload_time'] for f in st.session_state.uploaded_files.values())
                st.metric("最新上传", newest_time.strftime('%m-%d'))
            
            for file_hash, file_info in st.session_state.uploaded_files.items():
                is_in_current = file_hash in st.session_state.current_files_hashes or file_hash == st.session_state.current_file_hash
                
                with st.expander(f"📄 {file_info['file_name']} {'✅' if is_in_current else ''}", expanded=False):
                    col1, col2, col3 = st.columns([3, 1, 1])
                    
                    with col1:
                        st.write(f"**文件哈希:** {file_hash[:16]}...")
                        st.write(f"**大小:** {file_info['file_size']:,} bytes")
                        st.write(f"**上传时间:** {file_info['upload_time'].strftime('%Y-%m-%d %H:%M')}")
                    
                    with col2:
                        if st.button("设为当前", key=f"current_{file_hash}", use_container_width=True):
                            st.session_state.current_file_hash = file_hash
                            st.session_state.current_files_hashes = [file_hash]
                            st.rerun()
                    
                    with col3:
                        if st.button("删除", key=f"remove_{file_hash}", use_container_width=True, type="secondary"):
                            if file_hash in st.session_state.uploaded_files:
                                del st.session_state.uploaded_files[file_hash]
                            st.session_state.conversation_history = [
                                item for item in st.session_state.conversation_history 
                                if item.get('file_hash') != file_hash and 
                                (not item.get('file_hashes') or file_hash not in item.get('file_hashes', []))
                            ]
                            st.rerun()
                    
                    related_single = len([item for item in st.session_state.conversation_history 
                                        if item.get('file_hash') == file_hash])
                    related_multi = len([item for item in st.session_state.conversation_history 
                                       if item.get('is_multi_file', False) and file_hash in item.get('file_hashes', [])])
                    
                    st.write(f"**关联记录:** {related_single}条单文档 + {related_multi}条多文档")
        else:
            st.info("暂无已存储文件")

else:
    if uploaded_files and not api_key:
        st.warning("⚠️ 请输入API Key以继续")
    elif not uploaded_files:
        st.info("📁 请上传PDF文件开始使用")