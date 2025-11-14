import cv2
import numpy as np
import os
import csv
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def load_first_image(input_directory):
    print(f"Procurando imagens em: {input_directory}")
    files = os.listdir(input_directory)
    print(f"Arquivos encontrados: {len(files)}")

    for fname in files:
        if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            continue

        fpath = os.path.join(input_directory, fname)
        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)

        if img is not None:
            print(f"Carregada: {fname}")
            print(f"  Shape: {img.shape}")
            print(f"  Valores: min={img.min()}, max={img.max()}")
            return img, fname, files

    raise FileNotFoundError(f"Nenhuma imagem válida em {input_directory}")


def circular_crop(image, radius=250, show=True):
    h, w = image.shape
    cx, cy = w // 2, h // 2

    # mascara circular
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    mask = dist <= radius

    cropped = np.zeros_like(image)
    cropped[mask] = image[mask]

    if show:
        temp = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)
        cv2.circle(temp, (cx, cy), radius, (0, 255, 0), 2)
        cv2.imshow('Circular Crop', temp)

    print(f"Crop circular: centro=({cx},{cy}), raio={radius}")
    return cropped


def create_brain_mask(image, threshold=35):
    # tira o fundo preto
    _, mask = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    return mask


def detect_dark_areas(image, threshold=82):
    # pega as areas escuras (invertido)
    _, dark = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY_INV)
    return dark


def segment_ventricles(binary_img, brain_mask, dark_threshold=82, brain_threshold=25):
    # segmenta ventriculos = areas escuras DENTRO do cerebro
    dark_areas = detect_dark_areas(binary_img, dark_threshold)
    ventricles = cv2.bitwise_and(dark_areas, brain_mask)

    print(f"\nSegmentação:")
    print(f"  Dark threshold: {dark_threshold}")
    print(f"  Brain threshold: {brain_threshold}")

    return ventricles, brain_mask, dark_areas


def connect_butterfly_ventricles(ventricles_mask):
    # tentativa de conectar as "asas" da borboleta que as vezes ficam separadas
    # usando fechamento morfologico com kernels diferentes

    # kernel horizontal - conecta horizontalmente
    k_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 5))
    closed_h = cv2.morphologyEx(ventricles_mask, cv2.MORPH_CLOSE, k_h)

    # kernel vertical - preenche gaps verticais
    k_v = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 10))
    closed_both = cv2.morphologyEx(closed_h, cv2.MORPH_CLOSE, k_v)

    # kernel circular pra suavizar
    k_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    final = cv2.morphologyEx(closed_both, cv2.MORPH_CLOSE, k_c)

    print("   → Aplicado fechamento morfologico")
    return final


def find_contours(binary_image):
    contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Contornos encontrados: {len(contours)}")
    return contours, hierarchy


def group_nearby_contours(contours, max_distance=30, target_area_range=(35000, 45000)):
    # agrupa fragmentos proximos que provavelmente sao do mesmo ventriculo
    # isso funciona porque as vezes o ventriculo ta quebrado em varios pedacos
    if len(contours) == 0:
        return []

    # pega info de cada contorno
    info_list = []
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 1000:  # ignora fragmentos muito pequenos
            continue

        M = cv2.moments(cnt)
        if M['m00'] == 0:
            continue

        cx = M['m10'] / M['m00']
        cy = M['m01'] / M['m00']

        info_list.append({
            'index': i,
            'contour': cnt,
            'centroid': (cx, cy),
            'area': area,
            'grouped': False
        })

    # ordena por area (maiores primeiro)
    info_list.sort(key=lambda x: x['area'], reverse=True)

    groups = []

    for info in info_list:
        if info['grouped']:
            continue

        group = [info]
        group_area = info['area']
        info['grouped'] = True

        # ja ta na faixa ideal? nem precisa agrupar
        if target_area_range[0] <= group_area <= target_area_range[1]:
            groups.append([c['contour'] for c in group])
            continue

        # tenta adicionar fragmentos proximos ate chegar no tamanho certo
        added_any = True
        while added_any and group_area < target_area_range[0]:
            added_any = False

            for other in info_list:
                if other['grouped']:
                    continue

                # distancia pro fragmento mais proximo do grupo
                min_dist = float('inf')
                for member in group:
                    dist = np.sqrt((member['centroid'][0] - other['centroid'][0])**2 +
                                  (member['centroid'][1] - other['centroid'][1])**2)
                    min_dist = min(min_dist, dist)

                if min_dist <= max_distance:
                    group.append(other)
                    group_area += other['area']
                    other['grouped'] = True
                    added_any = True

                    if group_area >= target_area_range[0]:
                        break

        groups.append([c['contour'] for c in group])

    print(f"   → {len(contours)} contornos -> {len(groups)} grupos")
    for i, g in enumerate(groups):
        area_total = sum(cv2.contourArea(c) for c in g)
        print(f"      Grupo {i+1}: {len(g)} fragmentos, {area_total:.0f}px")

    return groups


def merge_contours_in_group(group, image_shape):
    # junta varios contornos num so
    if len(group) == 1:
        return group[0]

    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, group, -1, 255, -1)

    merged, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(merged) > 0:
        return max(merged, key=cv2.contourArea)
    return group[0]


def split_connected_ventricles(contour, image_shape):
    # divide a borboleta em 2 partes (esquerda e direita) cortando no meio
    h, w = image_shape
    cx = w // 2

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    # separa esquerda e direita
    left_mask = mask.copy()
    left_mask[:, cx:] = 0

    right_mask = mask.copy()
    right_mask[:, :cx] = 0

    left_cnts, _ = cv2.findContours(left_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    right_cnts, _ = cv2.findContours(right_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = []
    if len(left_cnts) > 0:
        left_big = max(left_cnts, key=cv2.contourArea)
        if cv2.contourArea(left_big) > 500:
            result.append(left_big)

    if len(right_cnts) > 0:
        right_big = max(right_cnts, key=cv2.contourArea)
        if cv2.contourArea(right_big) > 500:
            result.append(right_big)

    print(f"   → Dividido em {len(result)} partes")
    return result


def select_best_ventricle_candidates(contours, image_shape, top_n=2, verbose=True):
    # seleciona os melhores candidatos a ventriculos
    # 1. agrupa fragmentos proximos
    # 2. se tiver um grande e central -> divide (borboleta)
    # 3. senao -> pega os 2 melhores por area e localizacao

    if len(contours) == 0:
        return []

    h, w = image_shape
    cx, cy = w / 2, h / 2

    print(f"\n{'='*80}")
    print("SELECAO DE VENTRICULOS")
    print(f"{'='*80}")
    print(f"Contornos iniciais: {len(contours)}")

    # ETAPA 1: AGRUPAR fragmentos próximos
    groups = group_nearby_contours(
        contours,
        max_distance=80,  # Distância máxima entre fragmentos (aumentado para agrupar melhor)
        target_area_range=(35000, 45000)  # Área alvo para ventrículos
    )

    # ETAPA 2: MESCLAR contornos em cada grupo
    merged_contours = []
    for i, group in enumerate(groups):
        merged = merge_contours_in_group(group, image_shape)
        merged_area = cv2.contourArea(merged)
        print(f"   Grupo {i+1} mesclado: área = {merged_area:.0f}px")
        merged_contours.append(merged)

    # ETAPA 3: FILTRAR regiões muito longe do centro
    # ventriculos sempre ficam perto do centro, entao descarta o resto
    filtered_contours = []
    max_allowed_dist = min(w, h) * 0.2  # 35% da menor dimensão

    for cnt in merged_contours:
        area = cv2.contourArea(cnt)
        if area < 5000:
            continue

        M = cv2.moments(cnt)
        if M['m00'] == 0:
            continue

        cnt_cx = M['m10'] / M['m00']
        cnt_cy = M['m01'] / M['m00']
        dist = np.sqrt((cnt_cx - cx)**2 + (cnt_cy - cy)**2)

        # remove se ta muito longe
        if dist > max_allowed_dist:
            print(f"   → Removido (distância={dist:.1f}px > {max_allowed_dist:.1f}px)")
            continue

        filtered_contours.append(cnt)

    print(f"   Após filtro de distância: {len(filtered_contours)} regiões")

    # ETAPA 4: SELECIONAR os melhores grupos por área e centralidade
    candidates = []

    for i, cnt in enumerate(filtered_contours):
        area = cv2.contourArea(cnt)

        M = cv2.moments(cnt)
        cnt_cx = M['m10'] / M['m00']
        cnt_cy = M['m01'] / M['m00']

        dist = np.sqrt((cnt_cx - cx)**2 + (cnt_cy - cy)**2)
        max_dist = np.sqrt(cx**2 + cy**2)
        centrality = 1 - (dist / max_dist)

        # score: privilegia area ideal e localizacao central
        if 35000 <= area <= 45000:
            area_score = 150  # bonus
        elif 25000 <= area <= 50000:
            area_score = min(area / 300, 100)
        else:
            area_score = min(area / 500, 50)

        centrality_score = centrality * 100
        final_score = area_score + centrality_score

        candidates.append({
            'index': i,
            'contour': cnt,
            'score': final_score,
            'area': area,
            'centrality': centrality,
            'centroid': (cnt_cx, cnt_cy)
        })

    if len(candidates) == 0:
        print("Nenhum candidato!")
        return []

    candidates.sort(key=lambda x: x['score'], reverse=True)
    best = candidates[0]

    # caso 1: unico grande e central = divide
    if best['area'] > 50000 and best['centrality'] > 0.7:
        print(f"\n{'='*80}")
        print("VENTRICULOS CONECTADOS (borboleta)")
        print(f"   Area: {best['area']:.0f}px, Central: {best['centrality']:.3f}")

        split_cnts = split_connected_ventricles(best['contour'], image_shape)
        if len(split_cnts) == 2:
            areas = [cv2.contourArea(c) for c in split_cnts]
            print(f"   Dividido: {areas[0]:.0f}px | {areas[1]:.0f}px")

        print(f"{'='*80}\n")
        return split_cnts

    # caso 2: multiplos separados
    selected = candidates[:min(top_n, len(candidates))]

    print(f"\n{'='*80}")
    print(f"{len(selected)} VENTRICULOS SEPARADOS")
    for i, cand in enumerate(selected, 1):
        print(f"   #{i}: Area={cand['area']:.0f}px, Central={cand['centrality']:.3f}, Score={cand['score']:.1f}")
    print(f"{'='*80}\n")

    return [c['contour'] for c in selected]


def get_largest_contour(contours):
    if len(contours) == 0:
        return None

    largest = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
    areas = [cv2.contourArea(c) for c in largest]
    print(f"Maiores: {areas}")
    return largest


def draw_contours_on_image(image, contours, color=(0, 255, 0), thickness=2):
    if image.ndim == 2:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = image.copy()

    cv2.drawContours(img_bgr, contours, -1, color, thickness)
    return img_bgr


def calculate_descriptors(contours):
    # calcula os 6 descritores rapidinho
    if not contours or len(contours) == 0:
        return {
            'total_area': 0,
            'avg_circularity': 0,
            'eccentricity': 0,
            'total_perimeter': 0,
            'avg_solidity': 0,
            'avg_aspect_ratio': 0
        }

    total_area = sum(cv2.contourArea(c) for c in contours)

    # circularidade
    circs = []
    for c in contours:
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if perim > 0:
            circs.append((4 * np.pi * area) / (perim ** 2))
    avg_circ = np.mean(circs) if circs else 0

    # excentricidade (maior contorno)
    largest = max(contours, key=cv2.contourArea)
    eccent = 0
    if len(largest) >= 5:
        try:
            ellipse = cv2.fitEllipse(largest)
            w, h = ellipse[1]
            a = max(w, h) / 2
            b = min(w, h) / 2
            if a > 0:
                eccent = np.sqrt(1 - (b**2 / a**2))
        except Exception:
            eccent = 0

    # perimetro total
    total_perim = sum(cv2.arcLength(c, True) for c in contours)

    # solidez
    solids = []
    for c in contours:
        area = cv2.contourArea(c)
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solids.append(area / hull_area)
    avg_solid = np.mean(solids) if solids else 0

    # aspect ratio
    aspects = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h > 0:
            aspects.append(w / h)
    avg_aspect = np.mean(aspects) if aspects else 0

    return {
        'total_area': total_area,
        'avg_circularity': avg_circ,
        'eccentricity': eccent,
        'total_perimeter': total_perim,
        'avg_solidity': avg_solid,
        'avg_aspect_ratio': avg_aspect
    }


def display_results(images_dict, descriptors=None, filename=None):
    # monta tudo numa janela so com matplotlib
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    # converte as imagens pra formato certo
    img_list = list(images_dict.items())

    # plota as 4 imagens
    for i, (name, img) in enumerate(img_list):
        if i >= 4:
            break

        row = i // 2
        col = i % 2
        ax = fig.add_subplot(gs[row, col])

        # converte pra RGB se for BGR ou grayscale
        if img.ndim == 2:
            ax.imshow(img, cmap='gray')
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)

        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.axis('off')

    # se tiver descritores, adiciona como texto
    if descriptors:
        text_str = "DESCRITORES:\n\n"
        text_str += f"Área Total: {descriptors['total_area']:.0f} px²\n"
        text_str += f"Circularidade: {descriptors['avg_circularity']:.3f}\n"
        text_str += f"Excentricidade: {descriptors['eccentricity']:.3f}\n"
        text_str += f"Perímetro: {descriptors['total_perimeter']:.1f} px\n"
        text_str += f"Solidez: {descriptors['avg_solidity']:.3f}\n"
        text_str += f"Aspect Ratio: {descriptors['avg_aspect_ratio']:.3f}"

        fig.text(0.98, 0.5, text_str,
                fontsize=14,
                verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                family='monospace')

    title = f'Pipeline de Segmentação - {filename}' if filename else 'Pipeline de Segmentação de Ventrículos'
    plt.suptitle(title, fontsize=16, fontweight='bold')

    # salva ao invés de mostrar (pra funcionar no WSL)
    if filename:
        save_path = f'pipeline_plot/pipeline_viz_{filename.replace(".png", "")}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Visualização salva: {save_path}")

    plt.close()


def process_brain_image(image_path, saving_path, dark_threshold=82, brain_threshold=25, crop_radius=250, csv_path='ventricle_descriptors.csv'):
    """Pipeline completo de processamento de imagem cerebral."""
    # 1. Carregar imagem
    if isinstance(image_path, str):
        if os.path.isdir(image_path):
            image, filename, files = load_first_image(image_path)
        else:
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            filename = os.path.basename(image_path)
    else:
        image = image_path
        filename = "image"

    # criar/abrir CSV pra salvar descritores
    csv_exists = os.path.exists(csv_path)
    csv_file = open(csv_path, 'a', newline='')
    csv_writer = csv.writer(csv_file)

    # escreve cabeçalho se arquivo novo
    if not csv_exists:
        csv_writer.writerow([
            'filename',
            'total_area',
            'avg_circularity',
            'eccentricity',
            'total_perimeter',
            'avg_solidity',
            'avg_aspect_ratio'
        ])
        print(f"   → CSV criado: {csv_path}")

    for image_file in files:
        image = cv2.imread(os.path.join(image_path, image_file), cv2.IMREAD_GRAYSCALE)
        image_original = image.copy()

        # 2. CROP CIRCULAR - Foca na região central (ventrículos)
        image_cropped = circular_crop(image, radius=crop_radius, show=False)

        # 3. Detectar áreas escuras (ventrículos)
        # primeiro remove o fundo preto do crop circular
        _, valid_area = cv2.threshold(image_cropped, 10, 255, cv2.THRESH_BINARY)

        # depois pega as areas escuras dentro da regiao valida
        _, dark_areas = cv2.threshold(image_cropped, dark_threshold, 255, cv2.THRESH_BINARY_INV)
        ventricles_mask = cv2.bitwise_and(dark_areas, valid_area)

        print("\nSegmentação:")
        print(f"  Dark threshold: {dark_threshold}")

        # 4. CONECTAR partes do ventrículo em forma de borboleta
        ventricles_mask_connected = connect_butterfly_ventricles(ventricles_mask)

        # 5. Encontrar contornos (na imagem CROPADA com ventrículos conectados)
        contours, _ = find_contours(ventricles_mask_connected)

        # 6. SELECIONAR OS 2 MELHORES CANDIDATOS A VENTRÍCULOS
        ventricle_contours = select_best_ventricle_candidates(
            contours,
            image_shape=image_cropped.shape,  # Usar shape da imagem CROPADA
            top_n=2,
            verbose=False
        )

        # 7. Pegar os 2 melhores (se houver)
        if len(ventricle_contours) > 0:
            largest_contour = ventricle_contours[:2]
        else:
            largest_contour = get_largest_contour(contours)  # Fallback

        # 8. TRADUZIR contornos da imagem cropada para coordenadas originais
        if largest_contour is not None and len(largest_contour) > 0:
            # Calcular offset do crop
            orig_h, orig_w = image_original.shape
            crop_h, crop_w = image_cropped.shape
            offset_x = (orig_w - crop_w) // 2
            offset_y = (orig_h - crop_h) // 2

            # Ajustar coordenadas dos contornos
            translated_contours = []
            for contour in largest_contour:
                translated = contour.copy()
                translated[:, :, 0] += offset_x  # Ajusta X
                translated[:, :, 1] += offset_y  # Ajusta Y
                translated_contours.append(translated)

            largest_contour = translated_contours

        # 9. Desenhar contornos na imagem ORIGINAL
        image_two_largests_contours = draw_contours_on_image(
            image_original, largest_contour if largest_contour is not None else [],
            color=(0, 255, 0), thickness=2
        )

        # 10. Calcular descritores
        descriptors = calculate_descriptors(largest_contour if largest_contour else [])

        # 11. Mostrar resultados numa janela so
        results = {
            'Original Cropped': image_cropped,
            'Ventricles Original': ventricles_mask,
            'Ventricles Connected': ventricles_mask_connected,
            'Final Result': image_two_largests_contours,
        }

        display_results(results, descriptors, image_file)
        cv2.imwrite(os.path.join(saving_path, f'segmented_{image_file}'), image_two_largests_contours)

        # 12. Salvar descritores no CSV
        csv_writer.writerow([
            image_file,
            descriptors['total_area'],
            descriptors['avg_circularity'],
            descriptors['eccentricity'],
            descriptors['total_perimeter'],
            descriptors['avg_solidity'],
            descriptors['avg_aspect_ratio']
        ])
        print("   → Descritores salvos no CSV")

    # fecha arquivo CSV
    csv_file.close()
    print(f"\n✅ CSV finalizado: {csv_path}")

    return {
        'image': image_original,
        'ventricles_mask': ventricles_mask,
        'contours': contours,
        'largest_contour': largest_contour
    }


if __name__ == '__main__':
    # Configurações
    INPUT_DIR = 'extracted_images'
    OUTPUT_DIR = './segmented_images'

    DARK_THRESHOLD = 85      
    BRAIN_THRESHOLD = 25     
    CROP_RADIUS = 250        

    # Processar imagem
    result = process_brain_image(
        INPUT_DIR,
        OUTPUT_DIR,
        dark_threshold=DARK_THRESHOLD,
        brain_threshold=BRAIN_THRESHOLD,
        crop_radius=CROP_RADIUS
    )
