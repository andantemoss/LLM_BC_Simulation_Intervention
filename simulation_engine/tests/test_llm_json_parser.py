import pytest
from llm_json_parser import extract_first_json_dict, extract_first_json_dict_numerical

def test_standard_json():
    input = '''
    { 
        "Q": "How would you rate your overall health during the past week? (`1`=Very poor; `2`=Poor, `3`=Fairly Poor, `4`=Average,  `5`=Fairly Good, `6`=Good, `7`=Excellent)", 
        "ResponseDistribution": { 
        "1": 0, "2": 0, "3": 5, "4": 20, "5": 30, "6": 35, "7": 10 
        }, 
        "Response": 6, 
        "Reasoning": "As a 46-year-old employed healthcare professional in Singapore with no personal or family history of breast cancer, a healthy lifestyle (non-smoker, moderate/no alcohol), and regular annual screenings, I possess strong factors contributing to good physical well-being. My belief that early detection ensures high survival rates and my proactive attitude towards health further support a positive self-assessment. While 'Above Average' risk from the recent assessment adds some psychological weight, my day-to-day functioning and general physical state remain robust, placing me in the 'Good' range rather than 'Excellent', acknowledging that occasional minor ailments are normal." 
        } 
    '''
    assert extract_first_json_dict(input) == { 
        "Q": "How would you rate your overall health during the past week? (`1`=Very poor; `2`=Poor, `3`=Fairly Poor, `4`=Average,  `5`=Fairly Good, `6`=Good, `7`=Excellent)", 
        "ResponseDistribution": { 
            "1": 0, "2": 0, "3": 5, "4": 20, "5": 30, "6": 35, "7": 10 
        }, 
        "Response": 6, 
        "Reasoning": "As a 46-year-old employed healthcare professional in Singapore with no personal or family history of breast cancer, a healthy lifestyle (non-smoker, moderate/no alcohol), and regular annual screenings, I possess strong factors contributing to good physical well-being. My belief that early detection ensures high survival rates and my proactive attitude towards health further support a positive self-assessment. While 'Above Average' risk from the recent assessment adds some psychological weight, my day-to-day functioning and general physical state remain robust, placing me in the 'Good' range rather than 'Excellent', acknowledging that occasional minor ailments are normal." 
    } 


def test_standard_json_with_diff_quotes1():
    input = '''
    { 
        "Q": "How would you rate your overall health during the past week? (`1`=Very poor; `2`=Poor, `3`=Fairly Poor, `4`=Average,  `5`=Fairly Good, `6`=Good, `7`=Excellent)", 
        "ResponseDistribution": { 
            '1': 0, '2': 0, '3': 5, '4': 20, '5': 30, '6': 35, '7': 10 
        }, 
        "Response": 6, 
        "Reasoning": "As a 46-year-old employed healthcare professional in Singapore with no personal or family history of breast cancer, a healthy lifestyle (non-smoker, moderate/no alcohol), and regular annual screenings, I possess strong factors contributing to good physical well-being. My belief that early detection ensures high survival rates and my proactive attitude towards health further support a positive self-assessment. While 'Above Average' risk from the recent assessment adds some psychological weight, my day-to-day functioning and general physical state remain robust, placing me in the 'Good' range rather than 'Excellent', acknowledging that occasional minor ailments are normal." 
        } 
    '''
    assert extract_first_json_dict(input) == None


def test_numerical_extraction():
    input = '''
    { 
        "Q": "How would you rate your overall health during the past week? (`1`=Very poor; `2`=Poor, `3`=Fairly Poor, `4`=Average,  `5`=Fairly Good, `6`=Good, `7`=Excellent)", 
        "ResponseDistribution": { 
        "1": 0, "2": 0, "3": 5, "4": 20, "5": 30, "6": 35, "7": 10 
        }, 
        "Response": 6, 
        "Reasoning": "My reasoning. It is quite long." 
        } 
    '''
    assert extract_first_json_dict_numerical(input) == (['6'], ["My reasoning. It is quite long."])

def test_quotes_handling():
    input = '''
    { 
        "Q": "How would you rate your overall health during the past week? (`1`=Very poor; `2`=Poor, `3`=Fairly Poor, `4`=Average,  `5`=Fairly Good, `6`=Good, `7`=Excellent)", 
        "ResponseDistribution": { 
        "1": 0, "2": 0, "3": 5, "4": 20, "5": 30, "6": 35, "7": 10 
        }, 
        “Response“: 6, 
        "Reasoning": "Reasoning given" 
        } 
    '''
    assert extract_first_json_dict(input) == { 
                "Q": "How would you rate your overall health during the past week? (`1`=Very poor; `2`=Poor, `3`=Fairly Poor, `4`=Average,  `5`=Fairly Good, `6`=Good, `7`=Excellent)", 
                "ResponseDistribution": { 
                    "1": 0, "2": 0, "3": 5, "4": 20, "5": 30, "6": 35, "7": 10 
                }, 
                "Response": 6, 
                "Reasoning": "Reasoning given" 
            } 

def test_malformed_json():
    input_text = '''
        { 
            "Q": "How would you rate your overall health during the past week? (`1`=Very poor; `2`=Poor, `3`=Fairly Poor, `4`=Average,  `5`=Fairly Good, `6`=Good, `7`=Excellent)", 
            "ResponseDistribution": { 
            "1": 0, "2": 0, "3": 5, "4": 20, "5": 30, "6": 35, "7": 10 
            }, 
            "Response": 6, 
            "Reasoning": "Reasoning given" 
            
        '''
    assert extract_first_json_dict(input_text) == None

