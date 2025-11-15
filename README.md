# Projeto – Análise de Imagens AXIAL com Modelos Rasos e Profundos

**Grupo:** César, Lucas e Victor  

---

## 🧮 Definição dos Componentes do Projeto (a partir da matrícula)

A partir da matrícula 1839908, foram definidos:

- **DS = 1839908 mod 3 = 2 → Dataset:** AXIAL  
- **NR = 1839908 mod 2 = 0 → Regressor raso:** Regressão Linear  
- **NC = 1839908 mod 2 = 0 → Classificador raso:** XGBoost  
- **ND = 1839908 mod 4 = 0 → Rede profunda:** ResNet50  

O objetivo do projeto é:

- Ler e pré-processar imagens **AXIAL**;
- Extrair características relevantes das imagens;
- Treinar e avaliar modelos rasos (**Regressão Linear** e **XGBoost**);
- Treinar e avaliar uma rede profunda (**ResNet50**);
- Disponibilizar uma **interface gráfica** para facilitar o uso do sistema.

---

## ✅ Checklist das Tarefas

### 1. Interface Gráfica 🖥️

- [ ] Menu principal com todas as funcionalidades  
- [ ] Função de acessibilidade (aumentar tamanho do texto)  
- [ ] Botão para carregar imagem  
- [ ] Botão para exibir histograma  
- [ ] Botão para rodar segmentação / classificação  
- [ ] Tela para exibir resultados dos modelos (métricas, gráficos, etc.)

> Tecnologias sugeridas para a interface:
> - **Tkinter** (mais simples e nativo do Python), ou  
> - **PyQt5 / PySide6** (mais completo, porém precisa instalar via `pip`).

### 2. Pipeline de Processamento de Imagens

- [ ] Leitura das imagens AXIAL  
- [ ] Pré-processamento (normalização, recortes, filtros, etc.)  
- [ ] Extração de características para os modelos rasos  
- [ ] Preparação dos dados para a ResNet50  

### 3. Modelos de Machine Learning

- [ ] Implementar **Regressão Linear** (regressor raso)  
- [ ] Implementar **XGBoost** (classificador raso)  
- [ ] Implementar **ResNet50** com fine-tuning ou feature extraction  
- [ ] Avaliar desempenho (acurácia, erro, métricas adequadas ao problema)

---

## 🧱 Estrutura Básica do Projeto

> Ajuste esta seção conforme a estrutura real do repositório.

- `src/` – código-fonte principal  
  - pré-processamento de imagens  
  - extração de características  
  - definição e treino dos modelos  
- `scripts/` – scripts de linha de comando (testes, automações)  
- `extracted_images/` – imagens AXIAL usadas no projeto  
- `requirements.txt` – lista de dependências Python  
- `README.md` – documentação do projeto  

---

## ⚙️ Instalação e Configuração do Ambiente (Linux / Pop!_OS / Ubuntu)

### 1. Pré-requisitos

- Python **3.10+** instalado  
- Git instalado  
- Sistema baseado em Debian/Ubuntu (Pop!_OS, Ubuntu, etc.)


cd ~/Documents/PucMinas/ProjetoPai

sudo apt update
sudo apt install python3-venv python3-full

pcd ~/Documents/PucMinas/ProjetoPai
source .venv/bin/activate

# 1) Criar uma pasta só para o teste
mkdir -p single_image

# 2) Copiar a imagem específica pra dentro dela
cp extracted_images/OAS2_0001_MR1_axl.png single_image/

# 3) Rodar o pipeline só nessa pasta
python -m scripts.run_smoke_test
python image_extractor.py extracted_images saida_segmentada

python -m scripts.process_dataset \
  single_image \
  saida_single \
  --csv descritores_single.csv \
  --dark-threshold 82 \
  --crop-radius 250 \
  --overview-dir overview_single