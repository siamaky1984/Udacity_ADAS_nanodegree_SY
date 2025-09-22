# ---------------------------------------------------------------------
# Project "Track 3D-Objects Over Time"
# Copyright (C) 2020, Dr. Antje Muntzinger / Dr. Andreas Haja.
#
# Purpose of this file : Kalman filter class
#
# You should have received a copy of the Udacity license together with this program.
#
# https://www.udacity.com/course/self-driving-car-engineer-nanodegree--nd013
# ----------------------------------------------------------------------
#

# imports
import numpy as np

# add project directory to python path to enable relative imports
import os
import sys
PACKAGE_PARENT = '..'
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))
import misc.params as params 

class Filter:
    '''Kalman filter class'''
    def __init__(self):
        pass

    def F(self):
        ############
        # TODO Step 1: implement and return system matrix F constant velocity model
        ############
        F = np.eye(6)
        # F[0:3, 3:6] = np.eye(3)
        F =  np.matrix([[1, 0, 0, params.dt,  0,  0],
                    [0, 1, 0,  0, params.dt,  0],
                    [0, 0, 1,  0,  0, params.dt],
                    [0, 0, 0,  1,  0,  0],
                    [0, 0, 0,  0,  1,  0],
                    [0, 0, 0,  0,  0,  1]])
        return F

        ############
        # END student code
        ############ 

    def Q(self):
        ############
        # TODO Step 1: implement and return process noise covariance Q for constant velocity model
        ############
        q = params.q
        dt = params.dt
        Q = [[q * dt**3 / 3, 0, 0, q * dt**2 / 2, 0, 0],
             [0, q * dt**3 / 3, 0, 0, q * dt**2 / 2, 0],
             [0, 0, q * dt**3 / 3, 0, 0, q * dt**2 / 2],
                [q * dt**2 / 2, 0, 0, q * dt, 0, 0],
                [0, q * dt**2 / 2, 0, 0, q * dt, 0],
                [0, 0, q * dt**2 / 2, 0, 0, q * dt]]
        
        
        Q = np.array(Q)
        return Q

        
        
        ############
        # END student code
        ############ 

    def predict(self, track):
        ############
        # TODO Step 1: predict state x and estimation error covariance P to next timestep, save x and P in track
        ############
        F = self.F()
        Q = self.Q()
        x = track.x
        P = track.P
        x = F @ x
        P = F @ P @ F.T + Q

        track.x = x
        track.P = P

        
        ############
        # END student code
        ############ 

    def update(self, track, meas):
        ############
        # TODO Step 1: update state x and covariance P with associated measurement, save x and P in track
        ############

        H = meas.sensor.get_H(track.x)
        R = meas.R
        gamma = self.gamma(track, meas)
        S = self.S(track, meas, H)

        K = np.linalg.solve(S.T, (track.P @ H.T).T).T  # Equivalent to track.P @ H.T @ np.linalg.inv(S) but avoids explicit inverse
        # Calucalte Kalman gain
        # K = track.P @ H.T @ np.linalg.inv(S)

        x = track.x + K @ gamma
        I = np.eye(len(track.x))
        P = (I - K @ H) @ track.P

        track.set_x(x)
        track.set_P(P)
        
        track.update_attributes(meas)
        ############
        # END student code
        ############ 
        
    
    def gamma(self, track, meas):
        ############
        # TODO Step 1: calculate and return residual gamma
        ############

        # H = meas.sensor.get_H(track.x)
        # z = meas.z
        # z_pred = H @ track.x
        # gamma = z - z_pred

        hx = meas.sensor.get_hx(track.x)
        print('<<<<<<<<<<<<<<<<', np.shape(meas.z), np.shape(hx))
        gamma = meas.z - hx
        
        return gamma
        ############
        # END student code
        ############ 

    def S(self, track, meas, H):
        ############
        # TODO Step 1: calculate and return covariance of residual S
        ############
        # P = track.P
        # R = meas.R
        # S = H @ P @ H.T + R

        H = meas.sensor.get_H(track.x)
        S = H @ track.P @ H.T + meas.R


        return S
        
        ############
        # END student code
        ############ 