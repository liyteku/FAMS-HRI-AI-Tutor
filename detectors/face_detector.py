import cv2
import mediapipe as mp
import numpy as np
import time

class FaceDetector:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def process(self, image):
        """
        Process the image and return the results.
        :param image: BGR image from OpenCV
        :return: results object from MediaPipe, and the processed RGB image
        """
        # To improve performance, optionally mark the image as not writeable to
        # pass by reference.
        image.flags.writeable = False
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        # Draw the face mesh annotations on the image.
        image.flags.writeable = True
        # We return the RGB image for consistency if needed, but usually we draw on BGR for OpenCV
        return results

    def draw_landmarks(self, image, results):
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                self.mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style())
                self.mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style())
                self.mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_iris_connections_style())
    
    def get_head_pose(self, image, results):
        """
        Estimate head pose (pitch, yaw, roll) from landmarks.
        Returns (pitch, yaw, roll) in degrees.
        """
        img_h, img_w, _ = image.shape
        face_3d = []
        face_2d = []

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                for idx, lm in enumerate(face_landmarks.landmark):
                    if idx == 33 or idx == 263 or idx == 1 or idx == 61 or idx == 291 or idx == 199:
                        if idx == 1:
                            nose_2d = (lm.x * img_w, lm.y * img_h)
                            nose_3d = (lm.x * img_w, lm.y * img_h, lm.z * 3000)

                        x, y = int(lm.x * img_w), int(lm.y * img_h)

                        # Get the 2D Coordinates
                        face_2d.append([x, y])

                        # Get the 3D Coordinates
                        face_3d.append([x, y, lm.z])       
                
                face_2d = np.array(face_2d, dtype=np.float64)
                face_3d = np.array(face_3d, dtype=np.float64)

                # The camera matrix
                focal_length = 1 * img_w
                cam_matrix = np.array([ [focal_length, 0, img_h / 2],
                                        [0, focal_length, img_w / 2],
                                        [0, 0, 1]])

                # The distortion parameters
                dist_matrix = np.zeros((4, 1), dtype=np.float64)

                # Solve PnP
                success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)

                # Get rotational matrix
                rmat, jac = cv2.Rodrigues(rot_vec)

                # Get angles
                angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

                # Get the y rotation degree
                x = angles[0] * 360
                y = angles[1] * 360
                z = angles[2] * 360
                
                # Adjust angles to be more intuitive (Pitch, Yaw, Roll)
                # Note: This mapping depends on the specific PnP points and camera setup.
                # Usually:
                # Pitch: Up/Down (X-axis)
                # Yaw: Left/Right (Y-axis)
                # Roll: Tilt (Z-axis)
                
                return x, y, z
        
        return None, None, None

    def get_mouth_ratio(self, image, results):
        """
        Calculate Mouth Aspect Ratio (MAR).
        Returns vertical_dist / horizontal_dist.
        """
        img_h, img_w, _ = image.shape
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Landmarks for mouth
                # Top lip bottom: 13
                # Bottom lip top: 14
                # Left corner: 61
                # Right corner: 291
                
                top = face_landmarks.landmark[13]
                bottom = face_landmarks.landmark[14]
                left = face_landmarks.landmark[61]
                right = face_landmarks.landmark[291]
                
                # Calculate distances
                # Vertical
                v_dist = np.linalg.norm(np.array([top.x * img_w, top.y * img_h]) - 
                                        np.array([bottom.x * img_w, bottom.y * img_h]))
                
                # Horizontal
                h_dist = np.linalg.norm(np.array([left.x * img_w, left.y * img_h]) - 
                                        np.array([right.x * img_w, right.y * img_h]))
                
                if h_dist == 0:
                    return 0
                
                ratio = v_dist / h_dist
                return ratio
                
        return None

    def get_brow_ratio(self, image, results):
        """
        Calculate Brow Ratio to detect frowning.
        Returns distance between inner brows / distance between outer eyes.
        Lower ratio = Brows closer together (Frowning).
        """
        img_h, img_w, _ = image.shape
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Landmarks
                # Left Brow Inner: 107
                # Right Brow Inner: 336
                # Left Eye Outer: 33
                # Right Eye Outer: 263
                
                l_brow_in = face_landmarks.landmark[107]
                r_brow_in = face_landmarks.landmark[336]
                l_eye_out = face_landmarks.landmark[33]
                r_eye_out = face_landmarks.landmark[263]
                
                # Calculate distances
                # Inner Brow Distance
                brow_dist = np.linalg.norm(np.array([l_brow_in.x * img_w, l_brow_in.y * img_h]) - 
                                           np.array([r_brow_in.x * img_w, r_brow_in.y * img_h]))
                
                # Outer Eye Distance (Face Width reference)
                eye_dist = np.linalg.norm(np.array([l_eye_out.x * img_w, l_eye_out.y * img_h]) - 
                                          np.array([r_eye_out.x * img_w, r_eye_out.y * img_h]))
                
                if eye_dist == 0:
                    return 0
                
                ratio = brow_dist / eye_dist
                return ratio
                
        return None

    def get_brow_eye_distance(self, image, results):
        """
        Calculate normalized distance between eyebrows and eyes.
        Returns average(left_dist, right_dist) / face_height.
        """
        img_h, img_w, _ = image.shape
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Landmarks
                # Left Eye Top: 159, Left Brow Bottom: 65
                # Right Eye Top: 386, Right Brow Bottom: 295
                # Face Height: Forehead 10, Chin 152
                
                l_eye_top = face_landmarks.landmark[159]
                l_brow_bot = face_landmarks.landmark[65]
                r_eye_top = face_landmarks.landmark[386]
                r_brow_bot = face_landmarks.landmark[295]
                
                forehead = face_landmarks.landmark[10]
                chin = face_landmarks.landmark[152]
                
                # Calculate distances
                # Left
                l_dist = np.linalg.norm(np.array([l_eye_top.x * img_w, l_eye_top.y * img_h]) - 
                                        np.array([l_brow_bot.x * img_w, l_brow_bot.y * img_h]))
                # Right
                r_dist = np.linalg.norm(np.array([r_eye_top.x * img_w, r_eye_top.y * img_h]) - 
                                        np.array([r_brow_bot.x * img_w, r_brow_bot.y * img_h]))
                
                # Face Height
                face_height = np.linalg.norm(np.array([forehead.x * img_w, forehead.y * img_h]) - 
                                             np.array([chin.x * img_w, chin.y * img_h]))
                
                if face_height == 0:
                    return 0
                
                avg_dist = (l_dist + r_dist) / 2
                normalized_dist = avg_dist / face_height
                return normalized_dist
                
        return None
