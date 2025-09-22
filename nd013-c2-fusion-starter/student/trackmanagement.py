# ---------------------------------------------------------------------
# Project "Track 3D-Objects Over Time"
# Copyright (C) 2020, Dr. Antje Muntzinger / Dr. Andreas Haja.
#
# Purpose of this file : Classes for track and track management
#
# You should have received a copy of the Udacity license together with this program.
#
# https://www.udacity.com/course/self-driving-car-engineer-nanodegree--nd013
# ----------------------------------------------------------------------
#

# imports
import numpy as np
import collections

# add project directory to python path to enable relative imports
import os
import sys
PACKAGE_PARENT = '..'
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))
import misc.params as params 

class Track:
    '''Track class with state, covariance, id, score'''
    def __init__(self, meas, id):
        print('creating track no.', id)
        M_rot = meas.sensor.sens_to_veh[0:3, 0:3] # rotation matrix from sensor to vehicle coordinates
        
        ############
        # TODO Step 2: initialization:
        # - replace fixed track initialization values by initialization of x and P based on 
        # unassigned measurement transformed from sensor to vehicle coordinates
        # - initialize track state and track score with appropriate values
        ############

        # self.x = np.matrix([[49.53980697],
        #                 [ 3.41006279],
        #                 [ 0.91790581],
        #                 [ 0.        ],
        #                 [ 0.        ],
        #                 [ 0.        ]])
        # self.P = np.matrix([[9.0e-02, 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00],
        #                 [0.0e+00, 9.0e-02, 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00],
        #                 [0.0e+00, 0.0e+00, 6.4e-03, 0.0e+00, 0.0e+00, 0.0e+00],
        #                 [0.0e+00, 0.0e+00, 0.0e+00, 2.5e+03, 0.0e+00, 0.0e+00],
        #                 [0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00, 2.5e+03, 0.0e+00],
        #                 [0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00, 2.5e+01]])

        # self.state = 'confirmed'
        # self.score = 0

        ### In the Track class, replace the fixed track initialization values by initialization of track.x and track.P based on the input meas, which is an unassigned lidar measurement object of type Measurement. Transform the unassigned measurement from sensor to vehicle coordinates with the sens_to_veh transformation matrix implemented in the Sensor class. Initialize the track state with 'initialized' and the score with 1./params.window, where window is the window size parameter, as learned in the track management lesson.
        self.x = np.matrix(np.zeros((6, 1))) # state vector
        self.x[0:3] = M_rot @ np.matrix([meas.z[0] ,
                                         meas.z[1],
                                         meas.z[2] ])
        self.x[3:6] = np.matrix([[0],
                                    [0],
                                    [0]])
        
        self.P = np.matrix(np.ones((6, 6)))
        # self.P[0:3, 0:3] = M_rot * np.diag([params.init_pos_var] * 3) * M_rot.T # position variance
        self.P[3:6, 3:6] = np.diag([params.sigma_p44**2, params.sigma_p55**2, params.sigma_p66**2]) # velocity variance
        # self.P[3, 3] = params.max_P # maximum variance for px and py
        # self.P[4, 4] = params.max_P # maximum variance for px and py
        # self.P[5, 5] = params.sigma_p66 # maximum variance for pz
        
        # set state and score
        self.state =  'initialized' # 'tentative' # track state
        self.score = 1./params.window # track score, initialized with 1/window as
        
        # learned in the track management lesson
        # self.update_attributes(meas)
        # set other attributes
 
       
        # as learned in the track management lesson
        self.sensor = meas.sensor # sensor that provided the measurement
        self.sensor_name = meas.sensor.name # sensor name
        self.sensor_fov = meas.sensor.fov # sensor field of view
        self.sensor_to_veh = meas.sensor.sens_to_veh # transformation from sensor to
        # vehicle coordinates
        self.veh_to_sens = meas.sensor.veh_to_sens # transformation from vehicle to sensor coordinates
        

        
        ############
        # END student code
        ############ 
               
        # other track attributes
        self.id = id
        self.width = meas.width
        self.length = meas.length
        self.height = meas.height
        self.yaw =  np.arccos(M_rot[0,0]*np.cos(meas.yaw) + M_rot[0,1]*np.sin(meas.yaw)) # transform rotation from sensor to vehicle coordinates
        self.t = meas.t

    def set_x(self, x):
        self.x = x
        
    def set_P(self, P):
        self.P = P  
        
    def set_t(self, t):
        self.t = t  
        
    def update_attributes(self, meas):
        # use exponential sliding average to estimate dimensions and orientation
        if  meas.sensor.name == 'lidar':
            c = params.weight_dim
            self.width = c*meas.width + (1 - c)*self.width
            self.length = c*meas.length + (1 - c)*self.length
            self.height = c*meas.height + (1 - c)*self.height
            M_rot = meas.sensor.sens_to_veh
            self.yaw = np.arccos(M_rot[0,0]*np.cos(meas.yaw) + M_rot[0,1]*np.sin(meas.yaw)) # transform rotation from sensor to vehicle coordinates
        
        
###################        

class Trackmanagement:
    '''Track manager with logic for initializing and deleting objects'''
    def __init__(self):
        self.N = 0 # current number of tracks
        self.track_list = []
        self.last_id = -1
        self.result_list = []
        
    def manage_tracks(self, unassigned_tracks, unassigned_meas, meas_list):  
        ############
        # TODO Step 2: implement track management:
        # - decrease the track score for unassigned tracks
        # - delete tracks if the score is too low or P is too big (check params.py for parameters that might be helpful, but
        # feel free to define your own parameters)
        ############
        #         
        tracks_to_delete = []
        
        for i in unassigned_tracks:
            if i >= len(self.track_list):
                continue
                
            track = self.track_list[i]

            print( 'manage track', track.id, 'with state', track.state, 'and score', track.score)
            
            # Decrease score
            if meas_list and meas_list[0].sensor.in_fov(track.x):
                track.score -= 1./params.window
            elif meas_list and not meas_list[0].sensor.in_fov(track.x):
                # If the measurement is not in the field of view, decrease score more slowly    
                # track.score -= 0.1/params.window
                # track.score -= 0.5/params.window
                print('track not in fov, keep score unchanged')

            else:
                # If no measurement is available, decrease score very slowly
                # track.score -= 0.05/params.window
                print('no measurement received, keep score unchanged')
            
            # # Fix: Update state based on current score
            # if track.score >= params.confirmed_threshold:
            #     track.state = 'confirmed'
            # elif track.score > 0:  # Still has some confidence
            #     track.state = 'tentative'

            track.score = max(track.score, 0.0)
            
            # Check deletion criteria
            should_delete = False
            
            if track.state == 'confirmed' and track.score < params.delete_threshold:
                should_delete = True
                print('deleting confirmed track', track.id, 'with score', track.score)
            elif track.state == 'tentative' and (
                track.P[0,0] > params.max_P or 
                track.P[1,1] > params.max_P or 
                track.score <= 0  # Add score-based deletion for tentative tracks
            ):
                should_delete = True
                print('deleting tentative track', track.id, 'with P or low score')
            
            if should_delete:
                tracks_to_delete.append(track)
        
        # Delete tracks outside the loop to avoid index issues
        for track in tracks_to_delete:
            self.delete_track(track) 

                
        # # Loop through all unassigned tracks
        # for i in unassigned_tracks:
        #     if not(0 <= i <len(self.track_list)):
        #         print(f'item {i} not in track_list {self.track_list}, \n unassigned_tracks = {unassigned_tracks}')
        #         continue
        #     track = self.track_list[i]
        #     print(f'unassigned_tracks begin id = {track.id}, score = {track.score}, state = {track.state}')
        #     if meas_list:
        #         if meas_list[0].sensor.in_fov(track.x):
        #             print(f"Track {track.id} in FOV. -> reduce")
        #             track.score -= 1. / params.window
        #         else:
        #             print(f"Track {track.id} is not in FOV.")
        #     else:
        #         print(f"meas_list is empty!")
                    
                    
        #     track.score = max(track.score, 0.0)
        #     print(f'unassigned_tracks end id = {track.id}, score = {track.score}, state = {track.state}')
            
        #     # Delete the track if certain conditions are met
        #     if track.state == 'confirmed' and track.score < params.delete_threshold:
        #         self.delete_track(track)
        #     elif track.state == 'tentative' and track.score < 0.3:
        #         self.delete_track(track)
        #     elif track.P[0, 0] > params.max_P or track.P[1, 1] > params.max_P:
        #         self.delete_track(track)

        ############
        # END student code
        ############ 
            
        # initialize new track with unassigned measurement
        for j in unassigned_meas: 
            if meas_list[j].sensor.name == 'lidar': # only initialize with lidar measurements
                self.init_track(meas_list[j])
            

            
    def addTrackToList(self, track):
        self.track_list.append(track)
        self.N += 1
        self.last_id = track.id

    def init_track(self, meas):
        track = Track(meas, self.last_id + 1)
        self.addTrackToList(track)

    def delete_track(self, track):
        print('deleting track no.', track.id)
        self.track_list.remove(track)
        
    def handle_updated_track(self, track):      
        ############
        # TODO Step 2: implement track management for updated tracks:
        # - increase track score
        # - set track state to 'tentative' or 'confirmed'
        ############

        # increase track score
        track.score += 1./params.window
        # set track state to 'tentative' or 'confirmed'
        # if track.score < params.confirmed_threshold:
        #     track.state = 'tentative'

        # Cap the score to prevent it from growing indefinitely
        track.score = min(track.score, 1.0)

        if track.state == 'tentative' and track.score >= params.confirmed_threshold:
            track.state = 'confirmed'
            print(f'Track {track.id} confirmed with score {track.score:.3f}')
        elif track.state == 'confirmed' and track.score < params.confirmed_threshold - 0.1:  # Hysteresis
            track.state = 'tentative'
            print(f'Track {track.id} downgraded to tentative with score {track.score:.3f}')
        elif track.state == 'initialized' and track.score >= params.delete_threshold:
            track.state = 'tentative'
            print(f'Track {track.id} moved to tentative with score {track.score:.3f}')

            
        ############
        # END student code
        ############ 