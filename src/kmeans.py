import numpy as np
import pandas as pd


class Kmeans:

    def __init__(self, k, seed, max_iter=100):

        #constantes
        self.k = k
        self.seed = seed
        self.max_iter = max_iter

        #variaveis
        self.centroides = None
        self.grupos = None
        self.X = None

    def ler_excel(self, caminho_arquivo):
        #le a base, exclui a primeira e a ultima coluna e transforma em matriz
        df = pd.read_excel(caminho_arquivo)
        self.X = df.iloc[: , 1:-1].to_numpy()
        return self.X

    def inicializar_centroides(self):

        rng = np.random.default_rng(self.seed)

        #essa funcao sorteia k linhas na matriz X, com replace = False, nao repete
        centroides = rng.choice(self.X, size=self.k, replace=False)
        return centroides

    def distancia_euclidiana(self, x1, x2):

        diferencas_dos_elementos = []

        n = 0

        while n < len(x1):
            diferenca = x1[n] - x2[n]
            diferencas_dos_elementos.append(diferenca)
            n = n + 1

        diferenca_dos_elementos_quadrado = list(map(lambda x: x**2, diferencas_dos_elementos))
        distancia = np.sqrt(np.sum(diferenca_dos_elementos_quadrado))

        return float(distancia)

    def distancia_centroide_pontos(self, centroides):
        lista_tuplas = []
        n = 0

        for centroide in centroides:
            indice_ponto = 0
            for ponto in self.X:
                distancia = self.distancia_euclidiana(centroide, ponto)
                lista_tuplas.append((indice_ponto, n, distancia))
                indice_ponto = indice_ponto + 1
            n = n + 1

        #retorna ponto, centroide, distancia
        return lista_tuplas

    def atribuir_grupos(self, lista_tuplas):

        #comeca com distancia infinita para qualquer valor ser menor
        menor_distancia = [float("inf")] * len(self.X)
        grupos = [None] * len(self.X)

        for ponto, centroide, distancia in lista_tuplas:
            if distancia < menor_distancia[ponto]:
                menor_distancia[ponto] = distancia
                grupos[ponto] = centroide

        return grupos

    def atualizar_centroides(self, grupos):
        novos_centroides = []

        for c in range(self.k):
            #junta os pontos que cairam no grupo c
            pontos_do_grupo = []
            for i in range(len(self.X)):
                if grupos[i] == c:
                    pontos_do_grupo.append(self.X[i])

            #o novo centroide e a media desses pontos
            novos_centroides.append(np.mean(pontos_do_grupo, axis=0))

        return np.array(novos_centroides)

    def treinar(self):

        #passo 0: sorteia os centroides iniciais
        centroides = self.inicializar_centroides()

        for iteracao in range(self.max_iter):

            #passo 1: distancia de cada centroide ate cada ponto
            lista_tuplas = self.distancia_centroide_pontos(centroides)

            #passo 2: cada ponto vai para o centroide mais perto
            grupos = self.atribuir_grupos(lista_tuplas)

            #passo 3: cada centroide vai para a media dos pontos do seu grupo
            novos_centroides = self.atualizar_centroides(grupos)

            #se os centroides nao mudaram, o algoritmo convergiu
            if np.allclose(centroides, novos_centroides):
                print(f"Convergiu na iteracao {iteracao}")
                break

            centroides = novos_centroides

        #guarda os resultados no objeto
        self.centroides = centroides
        self.grupos = grupos


if __name__ == "__main__":
    modelo = Kmeans(k=3, seed=42)
    modelo.ler_excel("/home/fealmassy/Projects/KMeans/data/diabetes_pequeno.xlsx")
    modelo.treinar()

    print(modelo.grupos)
    print(modelo.centroides)
