import pandas as pd
import numpy as np
from ase.io import read
#from matminer.featurizers.structure import GlobalSymmetryFeatures, DensityFeatures
from pathlib import Path
import pickle
class DataProcessor:
    def __init__(self, csv_path: str, structure_path: str):
        """
        Args:
            csv_file:  CSV file containing target values and basic properties.
            structure_dir: pkl file containing crystal structure in ASE format .
        """
        self.csv_file = csv_path        # for holding the csv_file name which contains properties and target
        self.structure_file = structure_path # for holding the  structure_file name
        self.target = None  # numpy array of target values    (to hold only for particular targets as per sampling) #
        self.UIDs = []  # list of unique material identifiers (all in the dataset)
        self.crystal_structures = {}  # {uid: ASE Atoms object}  structure objects in ASE atoms (to hold only for particular structures as per sampling)
        #self.TE_data = None  # DataFrame with target and non-structural features idexed by UID
        #self.descriptors = None  # Combined structural + non-structural features

    def load_data(self):
        """Load CSV data and crystal structures."""
        try:
            # Load CSV data with correct column names         
            # Read CSV without assuming headers
            id_prop = pd.read_csv(self.csv_file)            # reading file into dataframe
            #id_prop.drop(columns=['Unnamed: 0','structure','pf_n','pf_p','m_n','m_p']) # dropping unnecessary columns    
            # Extract UIDs and target
            self.UIDs = list(id_prop['jid'].unique())             #Extract ids only
            #self.target=id_prop['mbj_bandgap'].to_numpy()          # band gap as target
            # Keep only relevant columns for TE_related properties as features
            id_prop = id_prop.rename(columns={"jid": "uid"})
            id_prop = id_prop.rename(columns={"mbj_bandgap": "target"})  # for including target 
            self.target = id_prop[['uid','target']].copy()
            #self.TE_data = id_prop[['uid','n','m','target']]#.to_numpy() #power factor for n and power factor of p-type ,,.LLy for seebecK n-type p-type effective mass
            #                                                                    # effective mass of electron and holes
            print(f"TE data loaded successfully from {self.csv_file}!")
            #return True
            
        except Exception as e:
            print(f"Error loading CSV data: {e}")
            return None
            # Load crystal structures 
        try:
            with open(self.structure_file, 'rb') as f:
                temp_structs = pickle.load(f)
                #self.crystal_structures=temp_structs    #the code assumes that uids in csv file and corresponding structures in pkl file is in oreder.
                #the pkl file for this bolztrap data set is list not dict... So I made sure that uids and strucutures are in order and created a dict with uid as key and structure as object pair
            self.crystal_structures={id: temp_structs[id] for i,id in enumerate(self.UIDs)}   #{#creating a dict of id: structure_object}
            print(f"Structures loaded successfully from {self.structure_file}!")
        except Exception as e:
            print(f"Error loading structures: {e}")
            return None

    def get_all_samples(self):
        # give all structures and TE_data, uids
        '''
        No parameter:
        Returns structures as dict, TE_data as DataFrame, uids as list
        '''
        #sampled_TE_data=self.TE_data   
        sampled_structures= self.crystal_structures
        sampled_uids=self.UIDs
        sampled_targets=self.target
        print('no. of total sample structures: ', len(sampled_uids))
        #print('no. of total sampled data points: ', sampled_TE_data.shape[0])
        return sampled_structures, sampled_targets

    def get_random_samples(self, sample_size):
        # Randomly sample data points from the entire dataset
        if len(self.UIDs) <= sample_size:
            print('Sample size is too large!')
        else:
            samples_idxs = np.random.choice(range(len(self.UIDs)), sample_size, replace=False)
            sampled_uids = [self.UIDs[i] for i in samples_idxs]
            sampled_targets =self.target[self.target['uid'].isin(sampled_uids)]#[self.target[i] for i in samples_idxs]
            # sampled_TE_data=self.TE_data[self.TE_data['uid'].isin(sampled_uids)]   
            sampled_structures= {key: self.crystal_structures[key] for key in sampled_uids if key in self.crystal_structures}

        print('no. of total sample structures: ', len(sampled_uids))
        #print('no. of total sampled data points: ', sampled_TE_data.shape[0])
        return sampled_structures, sampled_targets
#####---not using for present study#####################
"""
    def compute_descriptors(self):
        #Compute structure-based descriptors using matminer.
        if not self.crystal_structures:
            print("Error: Load structures first!")
            return False
            
        try:
            # Initialize featurizers
            featurizer = MultipleFeaturizer([
                GlobalSymmetryFeatures(),
                DensityFeatures()
            ])
            
            # Compute features for each structure
            features = []
            for uid in self.UIDs:
                struct = self.crystal_structures.get(uid)
                if struct:
                    # Convert ASE Atoms to pymatgen Structure
                    pmg_struct = AseAtomsAdaptor.get_structure(struct)
                    features.append(featurizer.featurize(pmg_struct))
                else:
                    features.append([np.nan] * len(featurizer.feature_labels()))
            
            # Create DataFrame of descriptors
            features_df = pd.DataFrame(features, columns=featurizer.feature_labels())
            features_df['uid'] = self.UIDs
            
            # Merge with TE_data
            self.descriptors = pd.merge(self.TE_data, features_df, on='uid')
            print(f"Generated {len(featurizer.feature_labels())} structure-based descriptors!")
            return True
            
        except Exception as e:
            print(f"Error computing descriptors: {e}")
            return False
"""
