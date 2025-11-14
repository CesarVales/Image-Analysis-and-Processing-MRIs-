import cv2
import matplotlib.pyplot as plt

# Carregar a imagem
image = cv2.imread('extracted_images/OAS2_0001_MR1_axl.png', cv2.IMREAD_GRAYSCALE)

print(f"Shape da imagem: {image.shape}")
print(f"Tipo de dados: {image.dtype}")
print(f"Valor mínimo: {image.min()}")
print(f"Valor máximo: {image.max()}")

# Calcular histograma
histogram = cv2.calcHist([image], [0], None, [256], [0, 256])

# Criar figura com imagem e histograma
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Mostrar imagem
ax1.imshow(image, cmap='gray')
ax1.set_title('Imagem Original')
ax1.axis('off')

# Mostrar histograma
ax2.plot(histogram)
ax2.set_title('Histograma de Intensidades')
ax2.set_xlabel('Intensidade de Pixel (0-255)')
ax2.set_ylabel('Frequência')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('histogram_analysis.png', dpi=150)
print("\nHistograma salvo em: histogram_analysis.png")
plt.close()

# Mostrar a imagem com OpenCV
cv2.imshow('Imagem do Cerebro', image)
print("\nPressione qualquer tecla para fechar a janela...")
cv2.waitKey(0)
cv2.destroyAllWindows()
