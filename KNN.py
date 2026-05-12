import numpy as np
 
 
 
def distance_euclidienne(x1 ,x2):
     distance = np.sqrt(np.sum((x1-x2)**2))
     return distance
 
def distance_manhattan( x1 ,x2):
     distance = np.sum(np.abs(x1-x2))
     return distance
 
def accuracy_(y_true, y_predict):
    accuracy = np.sum(y_predict == y_true)/len(y_true)
    return accuracy

def precision_(y_true, y_predict):
    classes = np.unique(y_true)
    precisions = []
    for c in classes:
        tp = np.sum((y_predict == c) & (y_true == c))
        fp = np.sum((y_predict == c) & (y_true != c))
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
    return np.mean(precisions)

def rappel_(y_true, y_predict):
    classes = np.unique(y_true)
    rappels = []
    for c in classes:
        tp = np.sum((y_predict == c) & (y_true == c))
        fn = np.sum((y_predict != c) & (y_true == c))
        rappels.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    return np.mean(rappels)

def f1_score(y_true, y_predict):
    precision1= precision_(y_true, y_predict)
    rappel1= rappel_(y_true, y_predict)
    if (precision1 + rappel1) > 0:
        score= ((2*precision1*rappel1) / (precision1 + rappel1))
    else:
        score = 0
    return score
     

def mae_(y_true, y_predict):
   mae = np.mean(np.abs(y_true - y_predict))
   return mae

def mse_(y_true, y_predict):
    mse = np.mean((y_true - y_predict) ** 2)
    return mse

def rmse_(y_true, y_predict):
     rmse = np.sqrt(mse_(y_true, y_predict))
     return rmse
 
 
def r2_(y_true, y_predict):
    som_a = np.sum((y_true - y_predict) ** 2)
    som_b = np.sum((y_true - np.mean(y_true)) ** 2)
    if som_b > 0:
        r2= 1 - (som_a / som_b)
    else :
        r2 = 0
    return r2   





class KNN:
    def __init__(self, k=None, problem_type=None , distance_metric=None):
        self.k = k if k is not None else int(input("Nombre de voisins : "))
        self.problem_type = problem_type if problem_type is not None else input("Type de problème(classification/regression) : ")
        self.distance_metric = distance_metric if distance_metric is not None else input("Métrique de distance (euclidienne/manhattan) : ")
        #fonctions d'initialisation ou je définis les paramètres de ma classe (k, type de problème)
    
    
    
    def fit (self,X,Y):
        self.X_train=X
        self.Y_train=Y
        #fonctions pour entrainer le modèle a partir des données d'entrainement
        
    
    
    def predict(self , X):
        predictions=[self._predict(x) for x in X]
        return predictions 
    # c'est cette fonction qui va faire les prédictions 
        
    def _predict(self , x):
        #calcul de la distance 
        if self.distance_metric=="euclidienne":
            distances = [distance_euclidienne(x , x_train)for x_train in self.X_train]
        else:
            distances = [distance_manhattan(x , x_train)for x_train in self.X_train]
        
        #trier les distances et retourner les k voisins les plus proches 
        indices_voisins=np.argsort(distances)[:self.k]
        etiquettes_voisins=[self.Y_train[i] for i in indices_voisins] 
        return self.decisions(etiquettes_voisins)  
        
    def decisions(self,etiquettes_voisins):
         #CLASSIFICATION 
        #donner la classe majoritaire parmi les voisins  
        if self.problem_type=="classification":
            comptages = np.unique(etiquettes_voisins, return_counts=True)
            prediction = comptages[0][np.argmax(comptages[1])]
            return prediction
        
        #REGRESSSION
        #calculer la moyenne des valeurs des voisins
        else:
            predictions = np.mean(etiquettes_voisins) 
            return predictions   
        
    def metriques(self , X_test , y_true):
        y_predict = self.predict(X_test)
        y_predict = np.array(y_predict)  
        y_true = np.array(y_true)  
        
        
        if self.problem_type == "classification":
              resultats = {
            "accuracy"  : accuracy_(y_true, y_predict),
            "precision" : precision_(y_true, y_predict),
            "rappel"    : rappel_(y_true, y_predict),
            "f1_score"  : f1_score(y_true, y_predict)
        }
        else:
            resultats = {
            "mae"  : mae_(y_true, y_predict),
            "mse"  : mse_(y_true, y_predict),
            "rmse" : rmse_(y_true, y_predict),
            "r2"   : r2_(y_true, y_predict)
        }
        for nom, valeur in resultats.items():
            print(f"{nom} : {valeur:.4f}")

        return resultats 
        
        
       
    