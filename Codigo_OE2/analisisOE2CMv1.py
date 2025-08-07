#!/usr/bin/env python3
"""
Análisis Avanzado de Revisión Sistemática: Técnicas de Control Inteligente (OE2)

Este script realiza un análisis exhaustivo y profesional de los datos de la revisión sistemática
enfocado en el Objetivo Específico 02: Evaluar el rendimiento del sistema de control.

Columnas Analizadas:
- 2.1: Optimización del Rendimiento
- 2.2: Características de Respuesta Dinámica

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
from nltk.util import ngrams

from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import yake
import networkx as nx

warnings.filterwarnings('ignore', category=DeprecationWarning) 

# --- Setup Functions ---

def setup_nltk():
    """Descarga los recursos necesarios de NLTK si no están presentes."""
    required_nltk = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
    for package in required_nltk:
        try:
            nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else f'corpora/{package}')
        except LookupError:
            print(f"Descargando recurso de NLTK: {package}")
            nltk.download(package, quiet=True)

def check_and_create_directory(path):
    """Verifica si un directorio existe, de lo contrario lo crea."""
    if not os.path.exists(path):
        os.makedirs(path)

# --- Text Preprocessing ---

def preprocess_text(text, lemmatizer, stop_words):
    """Limpia y preprocesa el texto: tokeniza, lematiza y elimina stopwords."""
    if not isinstance(text, str):
        return []
    
    # Eliminar prefijos de categoría (e.g., "Performance Improvement: ")
    text = re.sub(r'^[a-zA-Z\s]+:\s', '', text)
    tokens = word_tokenize(text.lower())
    
    lemmas = [
        lemmatizer.lemmatize(token) for token in tokens 
        if token.isalpha() and len(token) > 2 and token not in stop_words
    ]
    return lemmas

# --- Analysis Functions ---

def plot_top_ngrams(corpus_tokens, n=2, top_n=20, output_path=".", file_suffix=""):
    """Calcula y grafica los n-gramas más frecuentes."""
    ngram_list = list(ngrams(corpus_tokens, n))
    ngram_counts = Counter(ngram_list)
    
    df_ngrams = pd.DataFrame(ngram_counts.most_common(top_n), columns=['N-gram', 'Frequency'])
    df_ngrams['N-gram'] = df_ngrams['N-gram'].apply(lambda x: ' '.join(x))
    
    plt.figure(figsize=(12, 10))
    sns.barplot(x='Frequency', y='N-gram', data=df_ngrams, palette='magma')
    plt.title(f'Top {top_n} {"Bigramas" if n==2 else "Trigramas"}', fontsize=16)
    plt.xlabel('Frecuencia', fontsize=12)
    plt.ylabel('Términos', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f'{"bigram" if n==2 else "trigram"}_frequency{file_suffix}.png'))
    plt.close()

def generate_word_cloud(corpus_tokens, output_path=".", file_suffix=""):
    """Genera y guarda una nube de palabras."""
    text = ' '.join(corpus_tokens)
    wordcloud = WordCloud(width=1600, height=800, background_color='white', colormap='viridis').generate(text)
    
    plt.figure(figsize=(20, 10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(os.path.join(output_path, f'word_cloud{file_suffix}.png'))
    plt.close()

def perform_tfidf_analysis(df, text_corpus, output_path=".", file_suffix=""):
    """Realiza análisis TF-IDF y guarda los términos más importantes por documento."""
    vectorizer = TfidfVectorizer(max_df=0.95, min_df=2, stop_words='english')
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

def perform_lda_topic_modeling(text_corpus, n_topics=5, output_path=".", file_suffix=""):
    """Realiza modelado de tópicos con LDA, visualiza y guarda los resultados."""
    vectorizer = CountVectorizer(max_df=0.9, min_df=5, stop_words='english')
    X = vectorizer.fit_transform(text_corpus)
    feature_names = vectorizer.get_feature_names_out()
    
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method='online')
    lda_topic_matrix = lda.fit_transform(X)
    
    # Visualizar tópicos
    fig, axes = plt.subplots(1, n_topics, figsize=(20, 8), sharex=True)
    axes = axes.flatten()
    for topic_idx, topic in enumerate(lda.components_):
        top_features_ind = topic.argsort()[:-11:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        weights = topic[top_features_ind]
        
        ax = axes[topic_idx]
        ax.barh(top_features, weights, color='c')
        ax.set_title(f'Tópico {topic_idx}', fontdict={'fontsize': 14})
    
    plt.suptitle('Tópicos Principales Descubiertos por LDA', fontsize=20)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_path, f'lda_topics{file_suffix}.png'))
    plt.close()
    
    return lda, lda_topic_matrix, feature_names

def generate_lda_reports(df, lda_model, lda_matrix, feature_names, output_path=".", file_suffix=""):
    """Genera reportes CSV a partir de los resultados de LDA."""
    df_topic_dist = pd.DataFrame(lda_matrix, columns=[f'Topic_{i}' for i in range(lda_model.n_components)])
    df_topic_dist = pd.concat([df[['Authors', 'Year']], df_topic_dist], axis=1)
    df_topic_dist.to_csv(os.path.join(output_path, f'report_lda_topic_distribution{file_suffix}.csv'), index=False)
    
    topic_keywords = []
    for topic_idx, topic in enumerate(lda_model.components_):
        top_words = [feature_names[i] for i in topic.argsort()[:-11:-1]]
        topic_keywords.append({
            'Topic_ID': topic_idx,
            'Top_Words': ', '.join(top_words)
        })
    df_topic_keywords = pd.DataFrame(topic_keywords)
    df_topic_keywords.to_csv(os.path.join(output_path, f'report_lda_top_words_per_topic{file_suffix}.csv'), index=False)

def analyze_co_occurrence(corpus_tokens, top_n=25, output_path=".", file_suffix=""):
    """Analiza la co-ocurrencia de términos, genera heatmap y red."""
    counts = Counter(corpus_tokens)
    top_terms = [term for term, count in counts.most_common(top_n)]
    
    co_occurrence_matrix = pd.DataFrame(0, index=top_terms, columns=top_terms)
    
    # Crear una lista de documentos (listas de tokens) para encontrar co-ocurrencias dentro del mismo documento
    processed_docs_tokens = [preprocess_text(doc, WordNetLemmatizer(), set(stopwords.words('english'))) for doc in df['corpus']]

    for doc_tokens in processed_docs_tokens:
        for i in range(len(doc_tokens)):
            for j in range(i + 1, len(doc_tokens)):
                term1 = doc_tokens[i]
                term2 = doc_tokens[j]
                if term1 in top_terms and term2 in top_terms and term1 != term2:
                    co_occurrence_matrix.loc[term1, term2] += 1
                    co_occurrence_matrix.loc[term2, term1] += 1

    plt.figure(figsize=(15, 12))
    sns.heatmap(co_occurrence_matrix, annot=False, cmap='viridis')
    plt.title('Mapa de Calor de Co-ocurrencia de Términos de Rendimiento', fontsize=16)
    plt.savefig(os.path.join(output_path, f'co_occurrence_heatmap{file_suffix}.png'))
    plt.close()
    
    G = nx.from_pandas_adjacency(co_occurrence_matrix)
    
    plt.figure(figsize=(18, 18))
    pos = nx.spring_layout(G, k=0.6, iterations=50)
    
    node_sizes = [counts[node] * 100 for node in G.nodes()]
    edge_widths = [G[u][v]['weight'] * 0.5 for u, v in G.edges()]
    
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='skyblue', alpha=0.8)
    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color='gray', alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=12, font_family='sans-serif')
    
    plt.title('Red de Co-ocurrencia de Términos de Rendimiento', fontsize=20)
    plt.axis('off')
    plt.savefig(os.path.join(output_path, f'co_occurrence_network{file_suffix}.png'))
    plt.close()
    
# --- Main Execution ---

def main():
    """Flujo principal de ejecución del análisis avanzado para OE2."""
    global df # Hacer df global para que analyze_co_occurrence pueda acceder a él
    
    # --- Configuración ---
    input_filename = 'datosCM.xlsx'
    output_dir = 'Resultados_Analisis_Avanzado_OE2'
    file_suffix = '_OE2'
    columns_to_analyze = [
        '2.1Optimización del Rendimiento',
        '2.2Características de Respuesta Dinámica'
    ]
    # Opción 1: Definir directamente en el código
    user_defined_stopwords = set([
        'specific', 'term', 'to', 'remove', # Ejemplo
        'para', 'del', 'con', 'respuesta'# Agrega aquí las palabras que quieras excluir siempre
    ])
    # --- Setup ---
    print("🚀 Iniciando configuración para OE2...")
    setup_nltk()
    check_and_create_directory(output_dir)
    lemmatizer = WordNetLemmatizer()
    nltk_stop_words = set(stopwords.words('english')) # Convertir a set para operaciones eficientes
    combined_stop_words = nltk_stop_words.union(user_defined_stopwords)
    print("✅ Configuración completada.")

    # --- Carga y Preprocesamiento de Datos ---
    print("\n🔄 Cargando y preprocesando datos para OE2...")
    try:
        df = pd.read_excel(input_filename)
    except FileNotFoundError:
        print(f"❌ Error: El archivo '{input_filename}' no se encontró.")
        return

    df['corpus'] = df[columns_to_analyze].apply(lambda x: ' '.join(x.dropna().astype(str)), axis=1)
    #df['processed_tokens'] = df['corpus'].apply(lambda x: preprocess_text(x, lemmatizer, stop_words))
    df['processed_tokens'] = df['corpus'].apply(lambda x: preprocess_text(x, lemmatizer, combined_stop_words))
    
    all_tokens = [token for sublist in df['processed_tokens'] for token in sublist]
    processed_corpus_docs = [' '.join(tokens) for tokens in df['processed_tokens']]
    print("✅ Datos cargados y preprocesados.")

    # --- Ejecución de Análisis ---
    print("\n📊 Iniciando análisis de frecuencia y N-gramas para OE2...")
    plot_top_ngrams(all_tokens, n=2, top_n=20, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Gráfico de bigramas generado.")

    print("\n☁️ Generando nube de palabras para OE2...")
    generate_word_cloud(all_tokens, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Nube de palabras generada.")
    
    print("\n🔍 Realizando análisis TF-IDF para OE2...")
    perform_tfidf_analysis(df, processed_corpus_docs, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Reporte TF-IDF generado.")
    
    print("\n🔑 Extrayendo palabras clave con YAKE para OE2...")
    extract_yake_keywords(df, processed_corpus_docs, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Reporte YAKE generado.")

    print("\n📚 Realizando modelado de tópicos con LDA para OE2...")
    lda_model, lda_matrix, lda_features = perform_lda_topic_modeling(processed_corpus_docs, n_topics=5, output_path=output_dir, file_suffix=file_suffix)
    generate_lda_reports(df, lda_model, lda_matrix, lda_features, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Modelado de tópicos y reportes LDA generados.")
    
    print("\n🕸️ Analizando co-ocurrencia de términos para OE2...")
    analyze_co_occurrence(all_tokens, top_n=25, output_path=output_dir, file_suffix=file_suffix)
    print("✅ Gráficos de co-ocurrencia (heatmap y red) generados.")

    print(f"\n\n🎉 Análisis profesional para OE2 completado. Revise la carpeta '{output_dir}' para todos los artefactos.")

if __name__ == '__main__':
    main()