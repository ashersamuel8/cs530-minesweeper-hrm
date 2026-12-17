from pyautogui import *
import pyautogui
import time
import keyboard
import random
import win32api, win32con
print("start first")
square_identifier = [[(0,0,255),(8,8),"1"],[(0,123,0),(8,8),"2"],[(255,0,0),(8,12),"3"],[(0,0,123),(8,8),"4"],[(123,0,0),(4,4),"5"],[(0,0,0),(8,10),"BOMB"], [(255,255,255), (7,1), "EMPTY"], [(255,255,255), (7,0), "EMPTY"], [(255,255,255), (7,-1), "EMPTY"]]



print("TASK FINISHED")
class Square(object):
    def __init__(self, square_type, x_pos, y_pos, coords):
        self.square_type = square_type
        self.x_pos = x_pos
        self.y_pos = y_pos
        self.bombs_found = 0
        self.coords = coords
        squares_list.append(self)

    def __repr__(self):
        return f'{self.x_pos},{self.y_pos}'

def get_square_by_repr(iterable, iterator):
    for obj in iterable:
        if obj.__repr__() == iterator:
            return obj
    return None

def identify_square(square_x, square_y):
    for identify in square_identifier:
        rgb = shot.getpixel((square_x + identify[1][0], square_y + identify[1][1]))
        if rgb[0] == identify[0][0] and rgb[1] == identify[0][1] and rgb[2] == identify[0][2]:
            return identify[2]
    return "0"


def click(x, y, click_type="left"):

    win32api.SetCursorPos((x, y))
    if click_type == "left":
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)
    elif click_type == "right":
        win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTDOWN, 0, 0)
        win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTUP, 0, 0)



square_distance = 16
#gridx = 9 #easy x
#gridy = 9 #easy y
#gridx = 16 #intermediate x
#gridy = 16 #intermediate y
#gridx = 30 #expert x
#gridy = 16 #expert y
gridx = 40 #custom x
gridy = 35 #custom y
#start_coords = (444,152) # the easy coords
#start_coords = (436,152) # the intermediate coords
#start_coords = (426, 152) # the expert mode coords
start_coords = (346,152) # the custom coords
end_coords = (890, 392)
def get_squares():
    global squares_list
    squares_list = []
    for x in range(gridx):
        for y in range(gridy):
            print(x,y)
            Square(identify_square(start_coords[0] + x*square_distance, start_coords[1] + y*square_distance), x+1, y+1, (f"{start_coords[0] + x*square_distance},{start_coords[1] + y*square_distance}"))


def surrounding_squares_function(square):
    x_pos = square.x_pos
    y_pos = square.y_pos
    square1 = get_square_by_repr(squares_list,f'{x_pos-1},{y_pos}')
    square2 = get_square_by_repr(squares_list,f'{x_pos-1},{y_pos-1}')
    square3 = get_square_by_repr(squares_list,f'{x_pos-1},{y_pos+1}')
    square4 = get_square_by_repr(squares_list,f'{x_pos+1},{y_pos}')
    square5 = get_square_by_repr(squares_list,f'{x_pos+1},{y_pos-1}')
    square6 = get_square_by_repr(squares_list,f'{x_pos+1},{y_pos+1}')
    square7 = get_square_by_repr(squares_list,f'{x_pos},{y_pos+1}')
    square8 = get_square_by_repr(squares_list,f'{x_pos},{y_pos-1}')
    surrounding_squares_list = [square1, square2, square3, square4, square5, square6, square7, square8]
    bombs_found = 0
    empty_found = 0
    bomb_list = []
    empty_list = []
    for surrounding_square in surrounding_squares_list:
        if surrounding_square != None:
            if surrounding_square.square_type == "BOMB":
                bombs_found = bombs_found + 1
                print("A BOMB FOUND")
                bomb_list.append(surrounding_square)
            elif surrounding_square.square_type == "EMPTY":
                print("EMPTY SQUARE FOUND")

                empty_found = empty_found + 1
                empty_list.append(surrounding_square)

    square.bombs_found = bombs_found
    if square.square_type != "BOMB" and square.square_type != "EMPTY" and square.square_type != "0":
        print(square.square_type, bombs_found, empty_found)
        if (empty_found == 1 and bombs_found == int(square.square_type) - 1) or int(square.square_type) - bombs_found == empty_found: # so If there amount of bombs the square detects minus the bombs that have been found are the same as the amount of empty tiles that are found
            for empty_square in empty_list:
                click(int(empty_square.coords.split(',')[0]) + 5, int(empty_square.coords.split(',')[1]) + 5, click_type='right')
                print("CLICKING RIGHT")
                empty_square.square_type = "BOMB"
        if bombs_found == int(square.square_type):
            for empty in empty_list:
                if empty != None:
                    print("CLICKING LEFT")
                    print(f'{empty.coords} ')
                    click(int(empty.coords.split(',')[0]) + 5, int(empty.coords.split(',')[1]) + 5)



global squares_list
squares_list = []
import math
while keyboard.is_pressed('q') != True:
    while keyboard.is_pressed('s') != True:
        pass

    click(math.ceil(start_coords[0] + (gridx/2)*square_distance), math.ceil(start_coords[1] + (gridy/2)*square_distance))
    for _ in range(30):

        if keyboard.is_pressed('e') != True:
            shot = pyautogui.screenshot()
            print("starting")
            get_squares()
            print(squares_list)
            for s in squares_list:
                surrounding_squares_function(s)
