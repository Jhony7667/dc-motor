#!/usr/bin/env python3
"""
Análisis Definitivo con NMF para Revisión Sistemática (OE3) - v2 Corregida

Este script implementa un análisis profundo para el Objetivo Específico 03,
utilizando una lista de stopwords bilingüe y la técnica de modelado de tópicos
NMF (Non-Negative Matrix Factorization) para obtener tópicos de máxima
significancia. Genera todas las visualizaciones y reportes de trazabilidad.

Autor: Gemini
Fecha: 2025-07-27
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import os
import warnings

# --- NLP and Visualization Libraries ---
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF # CORREGIDO: Usando NMF en lugar de Nmf
import yake
import networkx as nx

warnings.filterwarnings('ignore', category=DeprecationWarning) 

# --- Setup Functions ---

def setup_nltk():
    """Descarga los recursos necesarios de NLTK si no están presentes."""
    required_nltk = ['punkt', 'stopwords', 'wordnet']
    for package in required_nltk:
        try:
            if package == 'stopwords':
                stopwords.words('english')
                stopwords.words('spanish')
            else:
                nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else f'corpora/{package}')
        except (LookupError, OSError):
            print(f"Descargando recurso de NLTK: {package}")
            nltk.download(package, quiet=True)

def check_and_create_directory(path):
    """Verifica si un directorio existe, de lo contrario lo crea."""
    if not os.path.exists(path):
        os.makedirs(path)

# --- Text Preprocessing ---

def get_custom_stopwords_oe3_final():
    """
    Devuelve un conjunto de stopwords bilingüe y agresivo para OE3.
    """
    stop_words = set(stopwords.words('english'))
    stop_words.update(set(stopwords.words('spanish')))
    
    custom_stopwords = {
        'application', 'industry', 'industrial', 'sector', 'technology', 'implementation', 
        'platform', 'use', 'based', 'control', 'motor', 'system', 'technique',
        'method', 'approach', 'model', 'propose', 'result', 'study', 'paper',
        'proposes', 'proposed', 'using', 'analysis', 'evaluation', 'design',
        'development', 'benefit', 'context', 'practical', 'area',
        'automation', 'simulation', 'robotic', 'automotive', 'aerospace', 'vehicle', 
        'drive', 'software', 'hardware', 'various', 'controller', 'different',
         'application', 'industry', 'industrial', 'sector', 'technology', 'implementation', 
        'platform', 'use', 'based', 'control', 'motor', 'system', 'technique',
        'method', 'approach', 'model', 'propose', 'result', 'study', 'paper',
        'proposes', 'proposed', 'using', 'analysis', 'evaluation', 'design',
        'development', 'benefit', 'context', 'practical', 'area', 'del','uso', 'pruebas',
        'mayor', 'mega', 'error', 'ship', 'distancia', 'recorrida', 'incluye', 'forward',
        'cambios', 'rapidez', 'durante', 'ide', 'como', 'parte', 'partir', 'parte', 'partir',
        'con', 'menor', 'aplicaciones', 'aplicaciones', 'aplicaciones', 'aplicaciones',
        'errores', 'los', 'mejora', 'tiempo', 'velocidad', 'recursos', 'lineales', 'para',
        'real', 'subida', 
        # Stopwords agresivas para eliminar las categorías principales y ver qué hay dentro
        'automation', 'simulation', 'robotic', 'automotive', 'aerospace', 'vehicle', 
        'drive', 'software', 'hardware', 'various'
    }
    stop_words.update(custom_stopwords)
    return stop_words

def preprocess_text(text, lemmatizer, stop_words):
    """Limpia y preprocesa el texto: tokeniza, lematiza y elimina stopwords."""
    if not isinstance(text, str):
        return []
    
    text = re.sub(r'^[a-zA-Z\s]+:\s', '', text)
    tokens = word_tokenize(text.lower())
    
    lemmas = [
        lemmatizer.lemmatize(token) for token in tokens 
        if token.isalpha() and len(token) > 2 and token not in stop_words
    ]
    return lemmas

# --- Analysis & Reporting Functions ---

def generate_word_cloud(corpus_tokens, output_path=".", file_suffix=""):
    """Genera y guarda una nube de palabras."""
    text = ' '.join(corpus_tokens)
    wordcloud = WordCloud(width=1600, height=800, background_color='white', colormap='cividis', max_words=100).generate(text)
    plt.figure(figsize=(20, 10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(os.path.join(output_path, f'word_cloud{file_suffix}.png'))
    plt.close()

def perform_nmf_topic_modeling(text_corpus, n_topics=4, output_path=".", file_suffix=""):
    """Realiza modelado de tópicos con NMF y visualiza los resultados."""
    vectorizer = TfidfVectorizer(max_df=0.9, min_df=3)
    X = vectorizer.fit_transform(text_corpus)
    feature_names = vectorizer.get_feature_names_out()
    
    # CORREGIDO: NMF en mayúsculas
    nmf = NMF(n_components=n_topics, random_state=42, beta_loss='kullback-leibler', solver='mu', max_iter=1000, alpha_W=0.00005, alpha_H=0.00005, l1_ratio=0.5)
    nmf_topic_matrix = nmf.fit_transform(X)
    
    fig, axes = plt.subplots(1, n_topics, figsize=(20, 8), sharex=True)
    axes = axes.flatten()
    for topic_idx, topic in enumerate(nmf.components_):
        top_features_ind = topic.argsort()[:-11:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        weights = topic[top_features_ind]
        
        ax = axes[topic_idx]
        ax.barh(top_features, weights, color='c')
        ax.set_title(f'Topic {topic_idx}', fontdict={'fontsize': 14})
    
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_path, f'nmf_topics{file_suffix}.png'))
    plt.close()
    
    return nmf, nmf_topic_matrix, feature_names

def generate_nmf_reports(df, nmf_model, nmf_matrix, feature_names, output_path=".", file_suffix=""):
    """Genera reportes CSV a partir de los resultados de NMF."""
    df_topic_dist = pd.DataFrame(nmf_matrix, columns=[f'Topic_{i}' for i in range(nmf_model.n_components)])
    df_topic_dist = pd.concat([df[['Authors', 'Year']].reset_index(drop=True), df_topic_dist], axis=1)
    df_topic_dist.to_csv(os.path.join(output_path, f'report_nmf_topic_distribution{file_suffix}.csv'), index=False)
    
    topic_keywords = []
    for topic_idx, topic in enumerate(nmf_model.components_):
        top_words = [feature_names[i] for i in topic.argsort()[:-11:-1]]
        topic_keywords.append({
            'Topic_ID': topic_idx,
            'Top_Words': ', '.join(top_words)
        })
    df_topic_keywords = pd.DataFrame(topic_keywords)
    df_topic_keywords.to_csv(os.path.join(output_path, f'report_nmf_top_words_per_topic{file_suffix}.csv'), index=False)

def analyze_co_occurrence(corpus_tokens, top_n=10, output_path=".", file_suffix=""):
    """Analiza la co-ocurrencia de los N términos principales."""
    counts = Counter(corpus_tokens)
    top_terms = [term for term, count in counts.most_common(top_n)]
    co_occurrence_matrix = pd.DataFrame(0, index=top_terms, columns=top_terms)
    processed_docs_tokens = [doc for doc in df['processed_tokens']]
    for doc_tokens in processed_docs_tokens:
        doc_top_terms = list(set([token for token in doc_tokens if token in top_terms]))
        for i in range(len(doc_top_terms)):
            for j in range(i + 1, len(doc_top_terms)):
                term1 = doc_top_terms[i]
                term2 = doc_top_terms[j]
                co_occurrence_matrix.loc[term1, term2] += 1
                co_occurrence_matrix.loc[term2, term1] += 1
    
    G = nx.from_pandas_adjacency(co_occurrence_matrix)
    plt.figure(figsize=(14, 14))
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    node_sizes = [counts[node] * 200 for node in G.nodes()]
    edge_widths = [G[u][v]['weight'] * 1.5 for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='skyblue', alpha=0.9)
    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color='gray', alpha=0.7)
    nx.draw_networkx_labels(G, pos, font_size=14, font_family='sans-serif', font_weight='bold')
    
    plt.axis('off')
    plt.savefig(os.path.join(output_path, f'co_occurrence_network{file_suffix}.png'))
    plt.close()

def perform_tfidf_analysis(df, text_corpus, output_path=".", file_suffix=""):
    """Realiza análisis TF-IDF y guarda los términos más importantes por documento."""
    vectorizer = TfidfVectorizer(max_df=0.95, min_df=2)
    tfidf_matrix = vectorizer.fit_transform(text_corpus)
    feature_names = vectorizer.get_feature_names_out()
    tfidf_results = []
    for i, row in df.iterrows():
        doc_vector = tfidf_matrix[i].toarray().flatten()
        top_indices = doc_vector.argsort()[-5:]
        top_terms = [feature_names[j] for j in top_indices if doc_vector[j] > 0][::-1]
        tfidf_results.append({
            'Authors': row['Authors'],
            'Year': row['Year'],
            'Top_TFIDF_Terms': ', '.join(top_terms)
        })
    df_tfidf = pd.DataFrame(tfidf_results)
    df_tfidf.to_csv(os.path.join(output_path, f'report_tfidf_top_terms{file_suffix}.csv'), index=False)

def extract_yake_keywords(df, text_corpus, output_path=".", file_suffix=""):
    """Extrae palabras clave con YAKE y las guarda en un reporte."""
    kw_extractor = yake.KeywordExtractor(lan="en", n=3, dedupLim=0.9, top=5)
    yake_results = []
    for i, text in enumerate(text_corpus):
        keywords = kw_extractor.extract_keywords(text)
        yake_results.append({
            'Authors': df.iloc[i]['Authors'],
            'Year': df.iloc[i]['Year'],
            'YAKE_Keywords': ', '.join([kw for kw, score in keywords])
        })
    df_yake = pd.DataFrame(yake_results)
    df_yake.to_csv(os.path.join(output_path, f'report_yake_keywords{file_suffix}.csv'), index=False)

# --- Main Execution ---

def main():
    """Flujo principal de ejecución del análisis definitivo para OE3."""
    global df
    
    # --- Configuración ---
    input_filename = 'datosCM.xlsx'
    output_dir = 'Resultados_Analisis_NMF_OE3_Corregido'
    file_suffix = '_OE3_nmf'
    columns_to_analyze = [
        '3.1Aplicaciones Industriales y Sectoriales',
        '3.2Tecnologías de Implementación'
    ]
    n_topics = 4

    # --- Setup ---
    print("🚀 Iniciando configuración para el análisis NMF de OE3...")
    setup_nltk()
    check_and_create_directory(output_dir)
    lemmatizer = WordNetLemmatizer()
    stop_words = get_custom_stopwords_oe3_final()
    print("✅ Configuración completada con stopwords bilingües y NMF.")

    # --- Carga y Preprocesamiento de Datos ---
    print("\n🔄 Cargando y preprocesando datos para OE3...")
    try:
        df_raw = pd.read_excel(input_filename)
        df = df_raw.dropna(subset=columns_to_analyze, how='all').copy()
    except FileNotFoundError:
        print(f"❌ Error: El archivo '{input_filename}' no se encontró.")
        return

    df['corpus'] = df[columns_to_analyze].apply(lambda x: ' '.join(x.dropna().astype(str)), axis=1)
    df['processed_tokens'] = df['corpus'].apply(lambda x: preprocess_text(x, lemmatizer, stop_words))
    
    df = df[df['processed_tokens'].apply(len) > 0].reset_index(drop=True)
    
    all_tokens = [token for sublist in df['processed_tokens'] for token in sublist]
    processed_corpus_docs = [' '.join(tokens) for tokens in df['processed_tokens']]
    print("✅ Datos cargados y preprocesados.")

    # --- Ejecución de Análisis y Generación de Reportes ---
    print("\n☁️ Generando nube de palabras definitiva...")
    generate_word_cloud(all_tokens, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Nube de palabras generada.")
    
    print("\n📚 Realizando modelado de tópicos con NMF...")
    nmf_model, nmf_matrix, nmf_features = perform_nmf_topic_modeling(processed_corpus_docs, n_topics=n_topics, output_path=output_dir, file_suffix=file_suffix)
    
    print("\n📝 Generando reportes de NMF...")
    generate_nmf_reports(df, nmf_model, nmf_matrix, nmf_features, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Reportes de distribución y palabras clave de tópicos NMF generados.")

    print("\n🕸️ Analizando co-ocurrencia de conceptos finales...")
    analyze_co_occurrence(all_tokens, top_n=10, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Gráfico de co-ocurrencia generado.")

    print("\n🔍 Generando reportes de trazabilidad adicionales (TF-IDF, YAKE)...")
    perform_tfidf_analysis(df, processed_corpus_docs, output_path=output_dir, file_suffix=file_suffix)
    extract_yake_keywords(df, processed_corpus_docs, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Reportes TF-IDF y YAKE generados.")
    
    print(f"\n\n🎉 Análisis definitivo para OE3 completado. Todos los artefactos están en la carpeta '{output_dir}'.")

if __name__ == '__main__':
    main()