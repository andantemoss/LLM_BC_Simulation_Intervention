import json
import re


########################################
########## Potential Alternative Implementation
##############################################
# from partial_json_parser import loads as json_loads
# def extract_first_json_dict(input_str):
#     try:
#         # print(json_loads(input_str))
#         return json_loads(input_str)
#     except:
#         print("Error when loading json")
#         return None

def extract_first_json_dict(input_str):
    '''
    Code to parse JSON, with fallbacks for incorrect quotes
    '''

    try:
        # Replace curly quotes with standard double quotes
        input_str = (
            input_str.replace("“", '"')
            .replace("”", '"')
            .replace("‘", "'")
            .replace("’", "'")
        )

        # Find the first JSON object or array in the input string
        first_brace = input_str.find("{")
        first_bracket = input_str.find("[")
        if first_brace == -1 and first_bracket == -1:
            return None
        if first_brace == -1:
            start_index, opening = first_bracket, "["  
        elif first_bracket == -1:
            start_index, opening = first_brace, "{"  
        else:
            if first_brace < first_bracket:
                start_index, opening = first_brace, "{"  
            else:
                start_index, opening = first_bracket, "["  

        closing = "}" if opening == "{" else "]"  
        stack = [closing]  
        in_string = False  
        escape = False  
        string_char = None  
        end_index = start_index + 1

        while stack and end_index < len(input_str):
            ch = input_str[end_index]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == string_char:
                    in_string = False
            else:
                if ch == '"' or ch == "'":
                    in_string = True
                    string_char = ch
                elif ch == "{":
                    stack.append("}")
                elif ch == "[":
                    stack.append("]")
                elif ch == stack[-1]:
                    stack.pop()
            end_index += 1

        json_str = input_str[start_index:end_index]
        json_dict = json.loads(json_str)
        return json_dict
    except (ValueError, json.JSONDecodeError):
        return None


def extract_first_json_dict_categorical(input_str):
    reasoning_pattern = r'"Reasoning":\s*"([^"]+)"'
    response_pattern = r'"Response":\s*"([^"]+)"'

    reasonings = re.findall(reasoning_pattern, input_str)
    responses = re.findall(response_pattern, input_str)

    return responses, reasonings


def extract_first_json_dict_numerical(input_str):
    reasoning_pattern = re.compile(r'"Reasoning":\s*"([^"]+)"')
    response_pattern = re.compile(r'"Response":\s*(\d+\.?\d*)')

    reasonings = reasoning_pattern.findall(input_str)
    responses = response_pattern.findall(input_str)
    return responses, reasonings
