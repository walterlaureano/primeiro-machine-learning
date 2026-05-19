#%%

import pandas as pd

df = pd.read_excel ("dados_frutas.xlsx")
df.head()
# %%

from sklearn import tree

arvore = tree.DecisionTreeClassifier ()
# %%

y = df['Fruta'] ##resposta

caracteristicas = ['Arredondada',	'Suculenta',	'Vermelha',	'Doce']
x = df[caracteristicas] ##características

# %%
x
# %%

#ISSO AQUI É MACHINE LEARNING!!!

arvore.fit(x, y)
# %%

arvore.predict([[0,0,0,0]])
# %%
import matplotlib.pyplot as plt
tree.plot_tree(arvore, feature_names = caracteristicas,
class_names=arvore.classes_,
filled=True)
# %%

proba = arvore.predict_proba([[0,0,0,0]])[0]
pd.Series(proba, index=arvore.classes_)
# %%
