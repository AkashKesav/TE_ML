import csv
import os
import functools
import ase
from CBFV import composition
from dscribe.descriptors import SineMatrix
from dscribe.descriptors import EwaldSumMatrix
from ase.io import read
import pandas as pd
import numpy as np
# In[ ]:
#initialize composition vector based featurizer:
class composition_vectorizer:
    def __init__(self,structures):
        self.structures=structures # python dictionary of ASE objects with keys as UIDs
        self.uids=list(structures.keys())
        self.crystals=list(structures.values())
        #self.target = target_values

    def get_composition_vectors(self):
        chemi_formulae=[struct.get_chemical_formula() for struct in self.crystals]
        #in the following, uid activate as dummy target
        df_chem_formulae = pd.DataFrame({'formula': chemi_formulae,'target': self.uids})  #here target is not actaully target. but simple uids
        x,y,formulae,skipped=composition.generate_features(df_chem_formulae,elem_prop='mat2vec')
        #create composition based feature vectors as data frame
        #x contains the feature vectors of input chemical composition and y contains the target values
        #formulae contain the formulae of actual chemical compostion
        #elem_prop  sepecifies which method to encode the features
        #X=x.to_numpy()
        #uids=list(y)
        #y.column='uid'
        cbfv_df=pd.concat([x,y],axis=1)
        cbfv_df.rename(columns={'target': 'uid'}, inplace=True) #renaming it into dummy 'target' column  into  original 'uid' 
        #cbfv_df=y+x  # vectors along with uids
        return cbfv_df
    
# Initializing Sine matrix featurizer
def Sine_matrix_Initialize(n_site_max):
    # if you want to change the way of treating permutation invariance, change here
    sm = SineMatrix(n_atoms_max=n_site_max, permutation="eigenspectrum", sparse=False)
    return sm

class Sine_matrix_featurizer:
    def __init__(self, dataset, n_site_max,njobs):
        """
        Initializes the Sine_matrix_featurizer class with a dataset.

        Args:
        dataset (list): A list of structures for which feature vectors will be generated.
        n_site_max (int): The maximum number of sites for the sine matrix.
        """
        self.crystal = dataset
        self.feature_vectors = []
        self.nmax = n_site_max
        self.njob = njobs
        self.sine_matrix_generator = Sine_matrix_Initialize(self.nmax)

    def sine_matrix(self, struct_list):
        """
        Generates a sine matrix feature vector for a given structure.

        Args:
        struct (Atoms): An ASE Atoms object representing the structure.

        Returns:
        np.ndarray: The sine matrix feature vector for the structure.
        """
        # struct_ase = AseAtomsAdaptor.get_atoms(struct)  # Uncomment if necessary
        print("Inititalized sine matrix featurization!")
        sine_matrix_fea = self.sine_matrix_generator.create(struct_list,n_jobs=self.njob)
        return sine_matrix_fea

    def generate_feature_vectors(self):
        """
        Iterates through the dataset and generates feature vectors for all structures.
        """
        print("collating structures!")
        structures=[self.crystal[struct_id] for struct_id in self.crystal]
        self.feature_vectors = self.sine_matrix(structures)

    def get_feature_vectors(self):
        """
        Returns the feature vectors generated from the dataset.

        Returns:
        list: A list of feature vectors.
        """
        return self.feature_vectors

# Initializing Ewald sum matrix featurizer
def ewald_sum_Initialize(n_site_max):
    # if you want to change the way of treating permutation invariance, change here
    # Setting up the Ewald sum matrix descriptor
    esm = EwaldSumMatrix(n_atoms_max=n_site_max, permutation="eigenspectrum", sparse=False)
    #sm = SineMatrix(n_atoms_max=n_site_max, permutation="eigenspectrum", sparse=False)
    return esm


class Ewald_sum_featurizer:
    def __init__(self, dataset, n_site_max,njobs):
        """
        Initializes the Ewald_sum_featurizer class with a dataset.

        Args:
        dataset (list): A list of structures for which feature vectors will be generated.
        n_site_max (int): The maximum number of sites for the Ewald sum matrix.
        """
        self.crystal = dataset
        self.feature_vectors = []
        self.nmax = n_site_max
        self.njob = njobs
        self.ewald_sum_generator = ewald_sum_Initialize(self.nmax)

    def ewald_sum_matrix(self, struct_list):
        """
        Generates a ewald_sum_matrix feature vector for a given list of structure.

        Args:
        struct (Atoms): An ASE Atoms object representing the structure.

        Returns:
        np.ndarray: The ewald sum matrix feature vector for the set of structure.
        """
        # struct_ase = AseAtomsAdaptor.get_atoms(struct)  # Uncomment if necessary
        print("Inititalized ewald_sum featurization!")
        ewald_sum_fea = self.ewald_sum_generator.create(struct_list,n_jobs=self.njob)
        return ewald_sum_fea

    def generate_feature_vectors(self):
        """
        Iterates through the dataset and generates feature vectors for all structures.
        """
        print("collating structures!")
        structures=[self.crystal[struct_id] for struct_id in self.crystal]
        self.feature_vectors = self.ewald_sum_matrix(structures)

    def get_feature_vectors(self):
        """
        Returns the feature vectors generated from the dataset.

        Returns:
        list: A list of feature vectors.
        """
        return self.feature_vectors

class Feature_Augmenter:
    # can be used in feature to combine specific featurize with thermo electric relavant data such as doping temperature etc.
    """
    Parameters
    ----------
    TE_df: DataFrame of TE related data (which would includes targets)
    feature_df: Any feature vector for each structure referred by unique ID
    Returns
    X is augumented input vectors for ML code
    Y -targets
    """
    def __init__(self, Target_df, Feature_df, random_seed=123):
        
        self.target_df = Target_df 
        self.feature_df = Feature_df
    def get_augmented_features(self):
        augmented_df = pd.merge(self.target_df, self.feature_df, on='uid', how='inner')
        augmented_df = augmented_df.drop(columns=['uid'])
        # Step 2: Extract 'target' as a separate array
        Y = augmented_df['target'].to_numpy()
        # Step 3: Convert the remaining columns into a NumPy array
        X = augmented_df.drop(columns=['target']).to_numpy()
        return X, Y
       
