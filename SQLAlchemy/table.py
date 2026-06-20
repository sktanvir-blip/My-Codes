from db import engine
from sqlalchemy import MetaData,Table,Column,Integer,String
metadata=MetaData() #meatdata stores the structure of the table
#creating table
users=Table(
    "users", #table name
    metadata,
    Column("id",Integer,primary_key=True),
    Column("name",String(50),nullable=False),
    Column("age",Integer,nullable=False),
    Column("Email",String,unique=True)
    )

