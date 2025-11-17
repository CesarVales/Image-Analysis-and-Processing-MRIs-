"""
Interface gráfica com Streamlit para segmentação de ventrículos cerebrais
Trabalho Prático - Processamento e Análise de Imagens
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.features import calculate_descriptors, draw_contours_on_image
from src.io import load_grayscale_image
from src.segmentation.ventricular import (
    circular_crop,
    connect_butterfly_ventricles,
    find_contours,
    get_largest_contours,
    select_best_ventricle_candidates,
)


# Configuração da página com acessibilidade
st.set_page_config(
    page_title="Segmentação de Ventrículos Cerebrais",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# CSS customizado para acessibilidade
def inject_custom_css(font_size: int = 16, high_contrast: bool = False):
    """Injeta CSS customizado com tamanho de fonte ajustável e alto contraste"""
    
    # Cores para alto contraste
    if high_contrast:
        bg_color = "#000000"
        text_color = "#FFFF00"
        button_bg = "#FFFF00"
        button_text = "#000000"
        border_color = "#FFFF00"
    else:
        bg_color = "#FFFFFF"
        text_color = "#1a1a1a"
        button_bg = "#0066cc"
        button_text = "#FFFFFF"
        border_color = "#004080"
    
    st.markdown(
        f"""
        <style>
        /* Tamanho de fonte ajustável */
        html, body, [class*="css"] {{
            font-size: {font_size}px;
        }}
        
        /* Alto contraste */
        .stApp {{
            background-color: {bg_color};
            color: {text_color};
        }}
        
        /* Botões com alto contraste */
        .stButton>button {{
            background-color: {button_bg};
            color: {button_text};
            font-weight: bold;
            border: 2px solid {border_color};
            font-size: {font_size}px;
        }}
        
        .stButton>button:hover {{
            background-color: {button_bg};
            border-color: {border_color};
            opacity: 0.8;
        }}
        
        /* Melhor contraste para títulos */
        h1, h2, h3 {{
            color: {text_color};
            font-weight: bold;
        }}
        
        /* Destaque para elementos interativos */
        .stRadio > label, .stCheckbox > label {{
            font-weight: 600;
            font-size: {font_size}px;
            color: {text_color};
        }}
        
        /* Feedback visual para foco */
        button:focus, input:focus, select:focus {{
            outline: 3px solid {border_color} !important;
            outline-offset: 2px !important;
        }}
        
        /* Alto contraste para texto */
        p, span, div, label {{
            color: {text_color};
        }}
        
        /* Sidebar com alto contraste */
        section[data-testid="stSidebar"] {{
            background-color: {bg_color};
        }}
        
        section[data-testid="stSidebar"] * {{
            color: {text_color};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def translate_contours(
    contours: list[np.ndarray], offset: tuple[int, int]
) -> list[np.ndarray]:
    """Translada contornos pelo offset especificado"""
    if not contours:
        return []
    
    offset_x, offset_y = offset
    translated: list[np.ndarray] = []
    for contour in contours:
        shifted = contour.copy()
        shifted[:, :, 0] += offset_x
        shifted[:, :, 1] += offset_y
        translated.append(shifted)
    return translated


def process_single_image(
    image: np.ndarray,
    dark_threshold: int = 82,
    crop_radius: int = 250,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Processa uma única imagem e retorna resultado e descritores"""
    
    # Crop circular
    cropped = circular_crop(image, radius=crop_radius)
    
    # Segmentação
    _, valid_area = cv2.threshold(cropped, 10, 255, cv2.THRESH_BINARY)
    _, dark_areas = cv2.threshold(cropped, dark_threshold, 255, cv2.THRESH_BINARY_INV)
    ventricles_mask = cv2.bitwise_and(dark_areas, valid_area)
    
    # Conexão morfológica
    ventricles_connected = connect_butterfly_ventricles(ventricles_mask)
    contours, _ = find_contours(ventricles_connected)
    
    # Seleção dos melhores candidatos
    ventricle_contours = select_best_ventricle_candidates(
        contours, image_shape=cropped.shape, top_n=2
    )
    if not ventricle_contours:
        ventricle_contours = get_largest_contours(contours, limit=2)
    
    # Traduzir contornos de volta para a imagem original
    if ventricle_contours:
        orig_h, orig_w = image.shape
        crop_h, crop_w = cropped.shape
        offset_x = (orig_w - crop_w) // 2
        offset_y = (orig_h - crop_h) // 2
        ventricle_contours = translate_contours(ventricle_contours, (offset_x, offset_y))
    
    # Desenhar resultado
    result_image = draw_contours_on_image(image, ventricle_contours)
    
    # Calcular descritores
    descriptors = calculate_descriptors(ventricle_contours)
    
    return result_image, ventricle_contours, descriptors


def numpy_to_pil(image: np.ndarray) -> Image.Image:
    """Converte numpy array para PIL Image"""
    if image.ndim == 2:
        return Image.fromarray(image)
    elif image.ndim == 3:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return Image.fromarray(image)


def display_image_with_zoom(image: np.ndarray, title: str, zoom_level: int):
    """Exibe imagem com controles de zoom interativos usando canvas"""
    st.markdown(f"**{title}**")
    
    pil_img = numpy_to_pil(image)
    
    # Aplicar zoom
    new_width = int(pil_img.width * zoom_level / 100)
    new_height = int(pil_img.height * zoom_level / 100)
    pil_img_resized = pil_img.resize((new_width, new_height), Image.LANCZOS)
    
    # Exibir imagem
    st.image(pil_img_resized, use_container_width=False)
    
    # Informações do zoom
    st.caption(f"Zoom: {zoom_level}% | Tamanho: {new_width}x{new_height}px")


def plot_scatterplot_matrix(df: pd.DataFrame, output_path: str = None):
    """Gera matriz de gráficos de dispersão para pares de características"""
    
    # Definir colunas de características
    feature_cols = [
        'total_area', 'avg_circularity', 'eccentricity',
        'total_perimeter', 'avg_solidity', 'avg_aspect_ratio'
    ]
    
    # Verificar se a coluna 'Group' existe
    if 'Group' not in df.columns:
        st.error(" A coluna 'Group' não foi encontrada no CSV. Certifique-se de que o dataset contém essa coluna.")
        return None
    
    # Mapear cores para classes
    color_map = {
        'Converted': 'black',
        'Nondemented': 'blue',
        'Demented': 'red'
    }
    
    # Criar figura com subplots
    n_features = len(feature_cols)
    fig, axes = plt.subplots(n_features, n_features, figsize=(18, 18))
    fig.suptitle('Matriz de Dispersão - Descritores dos Ventrículos', fontsize=16, y=0.995)
    
    for i, feat_y in enumerate(feature_cols):
        for j, feat_x in enumerate(feature_cols):
            ax = axes[i, j]
            
            if i == j:
                # Diagonal: histograma
                for group, color in color_map.items():
                    data = df[df['Group'] == group][feat_x].dropna()
                    if len(data) > 0:
                        ax.hist(data, alpha=0.5, color=color, label=group, bins=20)
                ax.set_ylabel('Frequência', fontsize=8)
                if i == 0:
                    ax.legend(loc='upper right', fontsize=6)
            else:
                # Fora da diagonal: scatterplot
                for group, color in color_map.items():
                    data = df[df['Group'] == group]
                    if len(data) > 0:
                        ax.scatter(
                            data[feat_x],
                            data[feat_y],
                            c=color,
                            label=group,
                            alpha=0.6,
                            s=30,
                            edgecolors='black',
                            linewidth=0.5
                        )
            
            # Labels
            if i == n_features - 1:
                ax.set_xlabel(feat_x, fontsize=8)
            else:
                ax.set_xticklabels([])
            
            if j == 0:
                ax.set_ylabel(feat_y, fontsize=8)
            else:
                ax.set_yticklabels([])
            
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Salvar figura se necessário
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def main():
    # Sidebar para acessibilidade
    with st.sidebar:
        st.header(" Configurações de Acessibilidade")
        
        font_size = st.slider(
            "Tamanho da Fonte",
            min_value=12,
            max_value=24,
            value=16,
            step=2,
            help="Ajuste o tamanho da fonte para melhor legibilidade",
        )
        
        high_contrast = st.checkbox(
            "Alto Contraste",
            value=False,
            help="Ativa modo de alto contraste (fundo preto com texto amarelo)",
        )
        
        st.markdown("---")
        st.header("🔧 Parâmetros de Processamento")
        
        dark_threshold = st.slider(
            "Limiar para Regiões Escuras",
            min_value=50,
            max_value=120,
            value=82,
            help="Limiar para identificar ventrículos (áreas escuras)",
        )
        
        crop_radius = st.slider(
            "Raio do Crop Circular",
            min_value=150,
            max_value=300,
            value=250,
            help="Raio em pixels para focar na região cerebral",
        )
        
        zoom_level = st.slider(
            "Nível de Zoom",
            min_value=50,
            max_value=300,
            value=100,
            step=25,
            help="Ampliação da imagem (%)",
        )
    
    # Aplicar CSS customizado (com alto contraste se ativado)
    inject_custom_css(font_size, high_contrast)
    
    # Cabeçalho principal
    st.title(" Segmentação de Ventrículos Cerebrais")
    st.markdown(
        """
        **Sistema de análise de imagens de ressonância magnética cerebral**
        
        Este aplicativo realiza a segmentação automática dos ventrículos laterais 
        em imagens de MRI e calcula descritores morfométricos para auxiliar no 
        diagnóstico da Doença de Alzheimer.
        """
    )
    
    # Menu de funcionalidades
    st.header(" Menu Principal")
    
    menu_option = st.radio(
        "Selecione uma funcionalidade:",
        [
            " Carregar e Visualizar Imagem",
            " Segmentação de Ventrículos",
            " Análise de Descritores",
            " Visualizar Dataset (CSV)",
            " Gráficos de Dispersão (Scatterplots)",
            " Sobre o Projeto",
        ],
        index=0,
    )
    
    st.markdown("---")
    
    # Funcionalidade 1: Carregar e Visualizar
    if menu_option == " Carregar e Visualizar Imagem":
        st.subheader("Carregar Imagem de MRI")
        
        uploaded_file = st.file_uploader(
            "Escolha uma imagem (.png, .jpg, .jpeg)",
            type=["png", "jpg", "jpeg"],
            help="Selecione uma imagem de ressonância magnética cerebral",
        )
        
        if uploaded_file is not None:
            # Converter para numpy array
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            
            if image is not None:
                st.success(f" Imagem carregada: {uploaded_file.name}")
                
                # Armazenar no session state
                st.session_state["current_image"] = image
                st.session_state["image_name"] = uploaded_file.name
                
                # Exibir imagem com zoom
                col1, col2 = st.columns(2)
                
                with col1:
                    display_image_with_zoom(image, "Imagem Original", zoom_level)
                
                with col2:
                    st.markdown("**Informações da Imagem**")
                    st.write(f"- **Dimensões:** {image.shape[1]} x {image.shape[0]} pixels")
                    st.write(f"- **Tipo:** {image.dtype}")
                    st.write(f"- **Valor mínimo:** {image.min()}")
                    st.write(f"- **Valor máximo:** {image.max()}")
                    st.write(f"- **Média:** {image.mean():.2f}")
                    st.write(f"- **Desvio padrão:** {image.std():.2f}")
    
    # Funcionalidade 2: Segmentação
    elif menu_option == " Segmentação de Ventrículos":
        st.subheader("Segmentação Automática dos Ventrículos")
        
        if "current_image" not in st.session_state:
            st.warning(" Por favor, carregue uma imagem primeiro na opção 'Carregar e Visualizar Imagem'")
        else:
            image = st.session_state["current_image"]
            image_name = st.session_state.get("image_name", "imagem.png")
            
            if st.button(" Processar Segmentação", type="primary"):
                with st.spinner("Processando..."):
                    result_image, contours, descriptors = process_single_image(
                        image, dark_threshold, crop_radius
                    )
                    
                    # Armazenar resultados
                    st.session_state["result_image"] = result_image
                    st.session_state["descriptors"] = descriptors
                    st.session_state["contours"] = contours
                
                st.success(" Segmentação concluída!")
            
            # Exibir resultados se disponíveis
            if "result_image" in st.session_state:
                col1, col2 = st.columns(2)
                
                with col1:
                    display_image_with_zoom(image, "Imagem Original", zoom_level)
                
                with col2:
                    result = st.session_state["result_image"]
                    display_image_with_zoom(result, "Resultado da Segmentação", zoom_level)
                
                # Botão de download
                result_pil = numpy_to_pil(st.session_state["result_image"])
                buf = io.BytesIO()
                result_pil.save(buf, format="PNG")
                st.download_button(
                    label=" Baixar Resultado",
                    data=buf.getvalue(),
                    file_name=f"segmented_{image_name}",
                    mime="image/png",
                )
    
    # Funcionalidade 3: Descritores
    elif menu_option == " Análise de Descritores":
        st.subheader("Descritores Morfométricos dos Ventrículos")
        
        if "descriptors" not in st.session_state:
            st.warning(" Execute a segmentação primeiro para calcular os descritores")
        else:
            descriptors = st.session_state["descriptors"]
            
            # Exibir em cards
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Área Total", f"{descriptors['total_area']:.0f} px²")
                st.metric("Circularidade Média", f"{descriptors['avg_circularity']:.3f}")
            
            with col2:
                st.metric("Excentricidade", f"{descriptors['eccentricity']:.3f}")
                st.metric("Perímetro Total", f"{descriptors['total_perimeter']:.1f} px")
            
            with col3:
                st.metric("Solidez Média", f"{descriptors['avg_solidity']:.3f}")
                st.metric("Aspect Ratio Médio", f"{descriptors['avg_aspect_ratio']:.3f}")
            
            st.markdown("---")
            
            # Tabela detalhada
            st.markdown("**Tabela de Descritores**")
            df = pd.DataFrame([descriptors])
            st.dataframe(df, use_container_width=True)
            
            # Exportar CSV
            csv = df.to_csv(index=False)
            st.download_button(
                label=" Exportar Descritores (CSV)",
                data=csv,
                file_name="descritores_ventriculos.csv",
                mime="text/csv",
            )
    
    # Funcionalidade 4: Visualizar Dataset
    elif menu_option == " Visualizar Dataset (CSV)":
        st.subheader("Carregar e Visualizar Dataset")
        
        uploaded_csv = st.file_uploader(
            "Carregar arquivo CSV com descritores",
            type=["csv"],
            help="Upload do CSV gerado pelo processamento em lote",
        )
        
        if uploaded_csv is not None:
            df = pd.read_csv(uploaded_csv)
            
            st.success(f" Dataset carregado: {len(df)} registros")
            
            # Estatísticas descritivas
            st.markdown("**Estatísticas Descritivas**")
            st.dataframe(df.describe(), use_container_width=True)
            
            st.markdown("---")
            
            # Visualizar dados
            st.markdown("**Dados Completos**")
            st.dataframe(df, use_container_width=True)
            
            # Armazenar no session state para usar nos scatterplots
            st.session_state["dataset_df"] = df
    
    # Funcionalidade 5: Gráficos de Dispersão
    elif menu_option == " Gráficos de Dispersão (Scatterplots)":
        st.subheader("Análise de Separabilidade por Classe")
        
        st.markdown(
            """
            **Gráficos de dispersão** mostram a relação entre pares de características e 
            permitem visualizar se as classes (Demented, Nondemented, Converted) são separáveis.
            
            -  **Vermelho**: Demented
            -  **Azul**: Nondemented  
            -  **Preto**: Converted
            """
        )
        
        # Verificar se há dataset carregado
        if "dataset_df" not in st.session_state:
            st.warning(" Por favor, carregue um dataset CSV primeiro na opção 'Visualizar Dataset (CSV)'")
        else:
            df = st.session_state["dataset_df"]
            
            if st.button(" Gerar Matriz de Dispersão", type="primary"):
                with st.spinner("Gerando gráficos..."):
                    fig = plot_scatterplot_matrix(df)
                    
                    if fig is not None:
                        st.pyplot(fig)
                        
                        # Salvar figura em buffer para download
                        buf = io.BytesIO()
                        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                        buf.seek(0)
                        
                        st.download_button(
                            label=" Baixar Matriz de Dispersão",
                            data=buf.getvalue(),
                            file_name="scatterplot_matrix.png",
                            mime="image/png",
                        )
                        
                        plt.close(fig)
    
    # Funcionalidade 6: Sobre
    elif menu_option == " Sobre o Projeto":
        st.subheader("Sobre o Projeto")
        
        st.markdown(
            """
            ### 🎓 Trabalho Prático - Processamento e Análise de Imagens
            
            **Instituição:** Pontifícia Universidade Católica de Minas Gerais (PUC Minas)
            
            **Curso:** Ciência da Computação
            
            **Disciplina:** Processamento e Análise de Imagens
            
            **Professor:** Alexei Machado
            
            ---
            
            ### Objetivo
            
            Este sistema realiza a segmentação automática dos ventrículos laterais 
            em imagens de ressonância magnética (MRI) cerebral para auxiliar no 
            diagnóstico da Doença de Alzheimer.
            
            ### Dataset
            
            Subconjunto do **OASIS-2 Dataset** (Open Access Series of Imaging Studies):
            - 150 indivíduos (60-96 anos)
            - Imagens longitudinais
            - Classes: Demented, Non-Demented, Converted
            
            ### Métodos Implementados
            
            1. **Pré-processamento:**
               - Crop circular para focar na região cerebral
               - Thresholding para identificar regiões escuras
            
            2. **Segmentação:**
               - Operações morfológicas (closing)
               - Detecção e seleção de contornos
               - Agrupamento de regiões candidatas
            
            3. **Caracterização:**
               - Área total
               - Circularidade média
               - Excentricidade
               - Perímetro total
               - Solidez média
               - Aspect ratio médio
            
            ### Referências
            
            Marcus, D. S., et al. (2010). "Open access series of imaging studies: 
            longitudinal MRI data in nondemented and demented older adults." 
            *Journal of Cognitive Neuroscience*, 22(12), 2677-2684.
            
            ### Recursos de Acessibilidade
            
            - Ajuste de tamanho de fonte
            - Alto contraste (fundo preto / texto amarelo)
            - Controles de zoom para imagens (50-300%)
            - Navegação por teclado
            - Feedback visual para foco
            """
        )
    
    # Rodapé
    st.markdown("---")


if __name__ == "__main__":
    main()