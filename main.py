# from crewai.flow.flow import Flow, listen, start, router, and_, or_
# from pydantic import BaseModel

# # BaseModel을 상속받아 상태와 타입을 정의함
# class MyFirstFlowState(BaseModel):

#     user_id: int = 1
#     is_admin: bool = False

# # flow : 에이전트들의 작업 순서와 로직을 담는 전체 실행 흐름의 틀
# class MyFirstFlow(Flow[MyFirstFlowState]):

#     @start() # Flow가 시작될 때 가장 먼저 실행될 함수를 지정하는 데코레이터
#     def first(self):
#         print(self.state.user_id)
#         print("Hello")

#     @listen(first) # 특정 함수가 끝나기를 기다렸다가, 그 결과가 나오면 바로 실행되게 만드는 데코레이터
#     def second(self):
#         self.state.user_id = 2
#         print("world")

#     # first 함수가 끝나기를 기다렸다가 실행
#     @listen(first)
#     def third(self):
#         print("!")

#     # and_ : 지정된 여러 개의 함수가 모두 끝났을 때 다음 단계를 실행하도록 묶어줌
#     # or_ : 지정된 여러 개의 함수 중 하나라도 끝나기를 기다렸다가 실행되는 함수
#     @listen(and_(second, third))
#     def final(self):
#         print(":)")

#     @router(final) # 결과에 따라 다음에 어떤 함수를 실행할지 경로를 결정하는 분기점 역할
#     def route(self):
#         if self.state.is_admin:
#             return "even" # even이라는 이벤트를 발생시켜 handle_even 함수를 실행
#         else:
#             return "odd" # odd라는 이벤트를 발생시켜 handle_odd 함수를 실행
    
#     # first 같은 함수가 아니라 even이라는 이벤트를 듣고 실행되는 함수
#     @listen("even")
#     def handle_even(self):
#         print("even")

#     @listen("odd")
#     def handle_odd(self):
#         print("odd")


# flow = MyFirstFlow()

# flow.plot() # flow의 실제 흐름을 도식화 해서 볼 수 있는 함수
# flow.kickoff()
from typing import List
from crewai.flow.flow import Flow, listen, start, router, and_, or_
from crewai import Agent
from pydantic import BaseModel
from crewai.agent import Agent
from crewai import LLM
from tools import web_search_tool
from seo_crew import SeoCrew
from virality_crew import ViralityCrew

class BlogPost(BaseModel):
    title: str
    subtitle: str
    sections: List[str]


class Tweet(BaseModel):
    content: str
    hashtags: str


class LinkedInPost(BaseModel):
    hook: str
    content: str
    call_to_action: str


class Score(BaseModel):

    score: int = 0
    reason: str = ""

class ContentPipelineState(BaseModel):

    # Inputs
    content_type: str = ""
    topic: str = ""

    # Internal
    max_length: int = 0
    research: str = ""
    score: Score | None = None

    # Content
    blog_post: BlogPost | None = None
    tweet: Tweet | None = None
    linkedin_post: LinkedInPost | None = None


class ContentPipelineFlow(Flow[ContentPipelineState]):

    @start()
    def init_content_pipeline(self):

        # validation
        if self.state.content_type not in ["tweet", "blog", "linkedin"]:
            raise ValueError("The content type is wrong.") # 입력된 content_type이 tweet, blog, linkedin 중 하나가 아니면 에러 발생
        # validation
        if self.state.topic == "":
            raise ValueError("The topic can't be blank.") # topic이 비어있으면 에러 발생

        if self.state.content_type == "tweet":
            self.state.max_length = 150
        elif self.state.content_type == "blog":
            self.state.max_length = 800
        elif self.state.content_type == "linkedin":
            self.state.max_length = 500

    @listen(init_content_pipeline)
    def conduct_research(self):
        researcher = Agent(
            role="Head Researcher",
            backstory="You're like a digital detective who loves digging up fascinating facts and insights. You have a knack for finding the good stuff that others miss.",
            goal=f"Find the most interesting and useful info about {self.state.topic}",
            tools=[web_search_tool],
        )

        self.state.research = researcher.kickoff(
            f"Find the most interesting and useful info about {self.state.topic}"
        )

    # research가 끝나면 실행. 다음에 어떤 콘텐츠 이벤트를 만들지 결정
    @router(conduct_research)
    def conduct_research_router(self):
        content_type = self.state.content_type

        if content_type == "blog":
            return "make_blog"
        elif content_type == "tweet":
            return "make_tweet"
        else:
            return "make_linkedin_post"

    @listen(or_("make_blog", "remake_blog")) # make_blog 또는 remake_blog 이벤트를 듣고 실행. 이벤트는 router 함수에서 발생시킴. 
    def handle_make_blog(self):
        
        blog_post = self.state.blog_post

        llm = LLM(model="openai/o4-mini", response_format=BlogPost)

        # 이미 게시된 글이 있다면 그 글을 AI에게 보여주며 개선해달라고 요청하고,
        # 게시글이 없다면 새로 만들어달라고 요청
        if blog_post is None:
            result = llm.call(
            f"""
            Make a blog post with SEO practices on the topic {self.state.topic} using the following research:

            <research>
            ================
            {self.state.research}
            ================
            </research>
            """
            )
        else:
            result = llm.call(
            f"""
            You wrote this blog post on {self.state.topic}, but it does not have a good SEO score because of {self.state.score.reason} 
            
            Improve it.

            <blog post>
            {self.state.blog_post.model_dump_json()} 
            </blog post>

            Use the following research.

            <research>
            ================
            {self.state.research}
            ================
            </research>
            """
            )

        self.state.blog_post = result

    @listen(or_("make_tweet", "remake_tweet"))
    def handle_make_tweet(self):
        tweet = self.state.tweet

        llm = LLM(model="openai/o4-mini", response_format=Tweet)

        if tweet is None:
            result = llm.call(
            f"""
            Make a tweet that can go viral on the topic {self.state.topic} using the following research:

            <research>
            ================
            {self.state.research}
            ================
            </research>
            """
            )
        else:
            result = llm.call(
            f"""
            You wrote this tweet on {self.state.topic}, but it does not have a good virality score because of {self.state.score.reason} 
            
            Improve it.

            <tweet>
            {self.state.tweet.model_dump_json()}
            </tweet>

            Use the following research.

            <research>
            ================
            {self.state.research}
            ================
            </research>
            """
            )

        self.state.tweet = result

    @listen(or_("make_linkedin_post", "remake_linkedin_post"))
    def handle_make_linkedin_post(self):
        linkedin_post = self.state.linkedin_post

        llm = LLM(model="openai/o4-mini", response_format=LinkedInPost)

        if linkedin_post is None:
            result = llm.call(
            f"""
            Make a linkedin post that can go viral on the topic {self.state.topic} using the following research:

            <research>
            ================
            {self.state.research}
            ================
            </research>
            """
            )
        else:
            result = llm.call(
            f"""
            You wrote this linkedin post on {self.state.topic}, but it does not have a good virality score because of {self.state.score.reason} 
            
            Improve it.

            <linkedin_post>
            {self.state.linkedin_post.model_dump_json()}
            </linkedin_post>

            Use the following research.

            <research>
            ================
            {self.state.research}
            ================
            </research>
            """
            )

        self.state.linkedin_post = result

    @listen(handle_make_blog)
    def check_seo(self):
        result = (
            SeoCrew()
            .crew()
            .kickoff(
                inputs={
                    "topic": self.state.topic,
                    "blog_post": self.state.blog_post.model_dump_json(),
                }
            )
        )
        self.state.score = result.pydantic

    # and_ : 지정된 여러 개의 함수가 모두 끝났을 때 다음 단계를 실행하도록 묶어줌
    # or_ : 지정된 여러 개의 함수 중 하나라도 끝나기를 기다렸다가 실행되는 함수
    # 이 경우는 handle_make_tweet 또는 handle_make_linkedin_post 함수 중 하나가 끝나기를 기다렸다가 check_virality 함수를 실행
    @listen(or_(handle_make_tweet, handle_make_linkedin_post))
    def check_virality(self):
        result = (
            ViralityCrew()
            .crew()
            .kickoff(
                inputs={
                    "topic": self.state.topic,
                    "content_type": self.state.content_type,
                    "content": (
                        self.state.tweet.model_dump_json()
                        if self.state.content_type == "tweet"
                        else self.state.linkedin_post.model_dump_json()
                    ),
                }
            )
        )
        self.state.score = result.pydantic

    @router(or_(check_seo, check_virality))
    def score_router(self):

        content_type = self.state.content_type
        score = self.state.score

        if score.score >= 8:
            return "check_passed"
        else:
            if content_type == "blog":
                return "remake_blog"
            elif content_type == "linkedin":
                return "remake_linkedin_post"
            else:
                return "remake_tweet"

    @listen("check_passed")
    def finalize_content(self):
        print("Finalizing content")

flow = ContentPipelineFlow()

flow.kickoff(
    inputs={
        "content_type": "linkedin",
        "topic": "AI Dog Training",
    },
)

flow.plot()