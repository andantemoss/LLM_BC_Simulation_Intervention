import json
import uuid

from genagents.modules.interaction import *
from genagents.modules.memory_stream import *
from simulation_engine.settings import LLM_MAX_TEMPERATURE, LLM_MIN_TEMPERATURE

# ############################################################################
# ###                        GENERATIVE AGENT CLASS                        ###
# ############################################################################


class GenerativeAgent:
    def __init__(self, agent_folder=None, agent_id=None):
        # MAX_TEMP = 0.9
        MAX_TEMP = LLM_MAX_TEMPERATURE
        # MIN_TEMP = 0.4
        MIN_TEMP = LLM_MIN_TEMPERATURE
        self.agent_id = agent_id
        if agent_folder:
            # We stop the process if the agent storage folder already exists.
            if not check_if_file_exists(f"{agent_folder}/scratch.json"):
                print("Generative agent does not exist in the current location.")
                return

            # Loading the agent's memories.
            with open(f"{agent_folder}/scratch.json") as json_file:
                scratch = json.load(json_file)
            with open(f"{agent_folder}/memory_stream/embeddings.json") as json_file:
                embeddings = json.load(json_file)
            with open(f"{agent_folder}/memory_stream/nodes.json") as json_file:
                nodes = json.load(json_file)

            self.id = uuid.uuid4()
            self.agent_id = agent_id or str(self.id)
            self.scratch = scratch

            meta_path = f"{agent_folder}/meta.json"
            if check_if_file_exists(meta_path):
                with open(meta_path) as json_file:
                    meta = json.load(json_file)
                self.temperature = meta.get("temperature", round(random.uniform(MIN_TEMP, MAX_TEMP), 2))
                self.model_used = meta.get("model_used", random.choice(LLM_MODELS))
            else:
                self.temperature = round(random.uniform(MIN_TEMP, MAX_TEMP), 2)
                self.model_used = random.choice(LLM_MODELS)

            self.memory_stream = MemoryStream(nodes, embeddings, model_used=self.model_used, temperature=self.temperature)

        else:
            self.id = uuid.uuid4()
            self.agent_id = agent_id or str(self.id)
            self.scratch = {}
            self.scratch.setdefault("latent_state", {})

            # add temperature, and model used
            self.temperature = round(random.uniform(MIN_TEMP, MAX_TEMP), 2)
            self.model_used = random.choice(LLM_MODELS)
            self.memory_stream = MemoryStream([], {}, model_used=self.model_used, temperature=self.temperature)

    def update_scratch(self, update):
        self.scratch.update(update)

    def package(self):
        """
        Packaging the agent's meta info for saving.

        Parameters:
          None
        Returns:
          packaged dictionary
        """
        return {"id": str(self.id), "temperature": self.temperature, "model_used": self.model_used}

    def save(self, save_directory):
        """
        Given a save_code, save the agents' state in the storage. Right now, the
        save directory works as follows:
        'storage/<agent_name>/<save_code>'

        As you grow different versions of the agent, save the new agent state in
        a different save code location. Remember that 'init' is the originally
        initialized agent directory.

        Parameters:
          save_code: str
        Returns:
          None
        """
        # Name of the agent and the current save location.
        storage = save_directory
        create_folder_if_not_there(f"{storage}/memory_stream")

        # Saving the agent's memory stream. This includes saving the embeddings
        # as well as the nodes.
        with open(f"{storage}/memory_stream/embeddings.json", "w") as json_file:
            json.dump(self.memory_stream.embeddings, json_file)
        with open(f"{storage}/memory_stream/nodes.json", "w") as json_file:
            json.dump(
                [node.package() for node in self.memory_stream.seq_nodes],
                json_file,
                indent=2,
            )

        # Saving the agent's scratch memories.
        with open(f"{storage}/scratch.json", "w") as json_file:
            json.dump(self.scratch, json_file, indent=2)

        # Saving the agent's meta information.
        with open(f"{storage}/meta.json", "w") as json_file:
            json.dump(self.package(), json_file, indent=2)

    def get_fullname(self):
        if "first_name" in self.scratch and "last_name" in self.scratch:
            return f"{self.scratch['first_name']} {self.scratch['last_name']}"
        else:
            return ""

    def get_self_description(self):
        return str(self.scratch)

    def remember(self, content, time_step=0, file_attachment=None, file_type=None):
        """
        Add a new observation to the memory stream.

        Parameters:
          content: The content of the current memory record that we are adding to
            the agent's memory stream.
        Returns:
          None
        """
        self.memory_stream.remember(content, time_step, file_attachment=file_attachment, file_type=file_type)

    def reflect(self, anchor, reflection_count=3, time_step=0, file_attachment=None, file_type=None):
        """
        Add a new reflection to the memory stream.

        Parameters:
          anchor: str reflection anchor
        Returns:
          None
        """
        self.memory_stream.reflect(anchor, reflection_count=reflection_count, time_step=time_step, file_attachment=file_attachment, file_type=file_type)

    def infer_latent_state(self, time_step=0, retrieval_count=80):
        
        anchor = """
        breast cancer risk,
        screening behaviour,
        healthcare trust,
        genetics beliefs,
        emotional reactions
        """

        latent_state = self.memory_stream.get_latentstate(
            anchor=anchor,
            retrieval_count=retrieval_count,
            time_step=time_step,
        )

        self.scratch["latent_state"] = latent_state

        return latent_state

    def categorical_resp(self, questions):
        ret = categorical_resp(self, questions)
        return ret

    def categorical_resp_sequential(self, questions):
        ret = categorical_resp_sequential(self, questions)
        return ret

    def numerical_resp_sequential(self, questions, float_resp=False):
        ret = numerical_resp_sequential(self, questions, float_resp)
        return ret

    def utterance(self, curr_dialogue, context=""):
        ret = utterance(self, curr_dialogue, context)
        return ret
