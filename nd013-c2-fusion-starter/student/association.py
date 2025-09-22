# ---------------------------------------------------------------------
# Project "Track 3D-Objects Over Time"
# Copyright (C) 2020, Dr. Antje Muntzinger / Dr. Andreas Haja.
#
# Purpose of this file : Data association class with single nearest neighbor association and gating based on Mahalanobis distance
#
# You should have received a copy of the Udacity license together with this program.
#
# https://www.udacity.com/course/self-driving-car-engineer-nanodegree--nd013
# ----------------------------------------------------------------------
#

# imports
import numpy as np
from scipy.stats.distributions import chi2

# add project directory to python path to enable relative imports
import os
import sys
PACKAGE_PARENT = '..'
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

import misc.params as params 

class Association:
    '''Data association class with single nearest neighbor association and gating based on Mahalanobis distance'''
    def __init__(self):
        self.association_matrix = np.matrix([])
        self.unassigned_tracks = []
        self.unassigned_meas = []
        
    def associate(self, track_list, meas_list, KF):
             
        ############
        # TODO Step 3: association:
        # - replace association_matrix with the actual association matrix based on Mahalanobis distance (see below) for all tracks and all measurements
        # - update list of unassigned measurements and unassigned tracks
        ############
        
        # create association matrix
        self.unassigned_tracks = list(range(len(track_list)))
        self.unassigned_meas = list(range(len(meas_list)))
        association_matrix = []

        INVALID_DISTANCE = 1e6  # large value for invalid distances

        for i, track in enumerate(track_list):
            print(f"Track {i}: position {track.x[0:3].flatten()}")
            print(f"  P diagonal: {np.diag(track.P)}")
            print(f"  P condition number: {np.linalg.cond(track.P)}")

            # self.unassigned_tracks.append(i)
            row = []
            for j, meas in enumerate(meas_list):
                
                # check if measurement lies in sensor's field of view
                # if not meas.sensor.in_fov(track.x):
                #     row.append(INVALID_DISTANCE)  # large value if not in FOV
                #     continue
                # calculate Mahalanobis distance
                MHD = self.MHD(track, meas, KF)
                # check if measurement lies inside gate
                # if not self.gating(MHD, meas.sensor):
                #     row.append(np.nan)
                #     continue
                # append Mahalanobis distance to row
                if self.gating(MHD, meas.sensor):
                    row.append(MHD)
                else:
                    row.append(INVALID_DISTANCE)
                
            association_matrix.append(row)

        self.association_matrix = np.array(association_matrix, dtype=float)

        if self.association_matrix.size == 0:
            print('no association possible')
            return

        # Remove tracks and measurements that have only NaN (no valid associations)
        # valid_track_indices = [i for i in range(self.association_matrix.shape[0]) if not np.all(np.isnan(self.association_matrix[i]))]
        # valid_meas_indices = [j for j in range(self.association_matrix.shape[1]) if not np.all(np.isnan(self.association_matrix[:, j]))]

        # self.association_matrix = self.association_matrix[np.ix_(valid_track_indices, valid_meas_indices)]
        # self.unassigned_tracks = [self.unassigned_tracks[i] for i in valid_track_indices]
        # self.unassigned_meas = [self.unassigned_meas[j] for j in valid_meas_indices]

        # if self.association_matrix.size == 0 or self.association_matrix.shape[0] == 0 or self.association_matrix.shape[1] == 0:
        #     print('no association possible')
        #     return

        # Debug: Print matrix statistics
        valid_entries = self.association_matrix[self.association_matrix < INVALID_DISTANCE]
        print(f"Association matrix shape: {self.association_matrix.shape}")
        print(f"Valid entries: {len(valid_entries)}")
        print(f"Min valid distance: {valid_entries.min() if len(valid_entries) > 0 else 'None'}")
        
        if len(valid_entries) == 0:
            print('no association possible - no valid distances')
            self.association_matrix = np.array([])
            return

        
        ############
        # END student code
        ############ 
                
    def get_closest_track_and_meas(self):
        ############
        # TODO Step 3: find closest track and measurement:
        # - find minimum entry in association matrix
        # - delete row and column
        # - remove corresponding track and measurement from unassigned_tracks and unassigned_meas
        # - return this track and measurement
        ############

        INVALID_DISTANCE = 1e6  # large value for invalid distances

        # the following only works for at most one track and one measurement
        update_track = 0
        update_meas = 0
        if self.association_matrix.shape[0] == 0 or self.association_matrix.shape[1] == 0:
            print('no association possible')
            return np.nan, np.nan   
        
        # find minimum entry in association matrix
        min_index = np.unravel_index(np.argmin(self.association_matrix, axis=None), self.association_matrix.shape)
        min_value = self.association_matrix[min_index]
        # if min_value == 0:
        #     print('no association possible')
        #     return np.nan, np.nan
        # if np.isnan(min_value):
        #     print('no association possible')
        #     return np.nan, np.nan

        # Check if minimum value is invalid
        if min_value >= INVALID_DISTANCE:
            print('no association possible - all distances invalid')
            return np.nan, np.nan


        update_track = self.unassigned_tracks[min_index[0]]
        update_meas = self.unassigned_meas[min_index[1]]

        # delete row and column
        self.association_matrix = np.delete(self.association_matrix, min_index[0], axis=0) # delete row
        self.association_matrix = np.delete(self.association_matrix, min_index[1], axis=1)
        
        # remove corresponding track and measurement from unassigned_tracks and unassigned_meas
        self.unassigned_tracks.remove(update_track)
        self.unassigned_meas.remove(update_meas)
        # return this track and measurement
        print('closest track:', update_track, 'closest measurement:', update_meas, 'with MHD:', min_value)
        
        return update_track, update_meas     

    def gating(self, MHD, sensor): 
        ############
        # TODO Step 3: return True if measurement lies inside gate, otherwise False
        ############
        
        # calculate chi2 value for gating threshold
        chi2_value = chi2.ppf(params.gating_threshold, sensor.dim_meas)
        # check if MHD is smaller than chi2 value
        if MHD < chi2_value :
            return True
        else:
            return False   
        
        ############
        # END student code
        ############ 
        
    def MHD(self, track, meas, KF):
        ############
        # TODO Step 3: calculate and return Mahalanobis distance
        ############
        
        H = meas.sensor.get_H(track.x) # Jacobian
        R = meas.R # measurement noise covariance
        S = H @ track.P @ H.T + R # innovation covariance
        gamma = KF.gamma(track, meas) # residual
        
        # Add debugging
        print(f"H shape: {H.shape}, gamma shape: {gamma.shape}, S shape: {S.shape}")
        print(f"  gamma values: {gamma.flatten()}")
        print(f"  S diagonal: {np.diag(S)}")
        print(f"  S determinant: {np.linalg.det(S)}")
        

        # Check for numerical issues
        if np.any(np.isnan(S)) or np.any(np.isinf(S)):
            print("Warning: S matrix contains NaN or Inf")
            return 1e6
        
        MHD = np.sqrt(gamma.T @ np.linalg.inv(S) @ gamma) # Mahalanobis distance
        
       
        ############
        # END student code
        ############ 
        return MHD
    
    def associate_and_update(self, manager, meas_list, KF):
        # associate measurements and tracks
        self.associate(manager.track_list, meas_list, KF)
    
        # update associated tracks with measurements
        while self.association_matrix.shape[0]>0 and self.association_matrix.shape[1]>0:
            
            # search for next association between a track and a measurement
            ind_track, ind_meas = self.get_closest_track_and_meas()
            if np.isnan(ind_track):
                print('---no more associations---')
                break
            track = manager.track_list[ind_track]
            
            # check visibility, only update tracks in fov    
            if not meas_list[0].sensor.in_fov(track.x):
                continue
            
            # Kalman update
            print('update track', track.id, 'with', meas_list[ind_meas].sensor.name, 'measurement', ind_meas)
            KF.update(track, meas_list[ind_meas])
            
            # update score and track state 
            manager.handle_updated_track(track)
            
            # save updated track
            manager.track_list[ind_track] = track
            
        # run track management 
        manager.manage_tracks(self.unassigned_tracks, self.unassigned_meas, meas_list)
        
        for track in manager.track_list:            
            print('track', track.id, 'score =', track.score)